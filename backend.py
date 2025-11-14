"""
Narrative AI - RAG-Powered News Intelligence Backend
WITH MAILGUN EMAIL INTEGRATION
"""

# Fix tokenizers warning - set this BEFORE importing sentence_transformers
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from flask import Flask, jsonify, request
from flask_cors import CORS
from datetime import datetime, timedelta
from typing import List, Dict
import numpy as np
import time
from collections import defaultdict
import json

# For news fetching
import requests

# For scheduling
try:
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger
    SCHEDULER_AVAILABLE = True
except ImportError:
    SCHEDULER_AVAILABLE = False
    print("⚠️  APScheduler not installed. Run: pip install APScheduler")

# For vector embeddings (RAG component)
try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    print("⚠️  sentence-transformers not installed. Run: pip install sentence-transformers")

# Initialize Flask
app = Flask(__name__)
CORS(app)

# Configuration
NEWS_API_KEY = os.getenv('NEWS_API_KEY', '460b9102c01e46caa8e507169b5139f3')
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY', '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')

# 🚀 MAILGUN CONFIGURATION
MAILGUN_CONFIG = {
    'api_key': os.getenv('MAILGUN_API_KEY', 'YOUR_MAILGUN_API_KEY'),  # Get from Mailgun dashboard
    'domain': os.getenv('MAILGUN_DOMAIN', 'YOUR_DOMAIN.mailgun.org'),  # e.g., 'mg.yourdomain.com'
    'from_email': os.getenv('MAILGUN_FROM_EMAIL', 'noreply@YOUR_DOMAIN.mailgun.org'),
    'from_name': 'Narrative AI News',
    'api_url': None,  # Will be set automatically
    'enabled': os.getenv('EMAIL_ENABLED', 'true').lower() == 'true'
}

# Set Mailgun API URL
if MAILGUN_CONFIG['domain']:
    MAILGUN_CONFIG['api_url'] = f"https://api.mailgun.net/v3/{MAILGUN_CONFIG['domain']}/messages"

# Subscriber storage
subscribers_file = 'subscribers.json'

def load_subscribers():
    """Load subscribers from file"""
    try:
        if os.path.exists(subscribers_file):
            with open(subscribers_file, 'r') as f:
                return json.load(f)
    except:
        pass
    return []

def save_subscribers(subscribers):
    """Save subscribers to file"""
    with open(subscribers_file, 'w') as f:
        json.dump(subscribers, f, indent=2)

# Initialize scheduler
if SCHEDULER_AVAILABLE:
    scheduler = BackgroundScheduler()
    scheduler.start()
else:
    scheduler = None

# Initialize Anthropic client
anthropic_client = None
if ANTHROPIC_API_KEY and ANTHROPIC_API_KEY != 'YOUR_API_KEY_HERE':
    try:
        import anthropic
        anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        print("✅ Anthropic API initialized successfully!")
    except ImportError:
        print("⚠️  anthropic package not installed. Run: pip install anthropic")
        print("   AI summaries will use fallback templates")
    except Exception as e:
        print(f"⚠️  Failed to initialize Anthropic API: {e}")
else:
    print("ℹ️  Anthropic API key not set. Using template-based summaries.")

# Initialize embedding model for RAG
if EMBEDDINGS_AVAILABLE:
    print("🚀 Loading sentence transformer model...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✅ Model loaded successfully!")
else:
    embedding_model = None

# Theme categories for classification
THEMES = {
    'climate': ['climate', 'environment', 'carbon', 'renewable', 'emissions', 'sustainability', 'green energy'],
    'tech': ['technology', 'AI', 'artificial intelligence', 'software', 'computer', 'digital', 'cyber'],
    'economy': ['economy', 'market', 'stock', 'finance', 'fed', 'inflation', 'GDP', 'economic'],
    'health': ['health', 'medical', 'vaccine', 'disease', 'hospital', 'drug', 'treatment', 'medicine']
}


# 📧 MAILGUN EMAIL FUNCTIONS

def send_email_mailgun(to_email: str, subject: str, html_content: str) -> bool:
    """
    Send email using Mailgun API
    
    Args:
        to_email: Recipient email address
        subject: Email subject
        html_content: HTML content of the email
        
    Returns:
        bool: True if email sent successfully, False otherwise
    """
    if not MAILGUN_CONFIG['enabled']:
        print("⚠️  Email sending disabled in configuration")
        return False
    
    if not MAILGUN_CONFIG['api_key'] or MAILGUN_CONFIG['api_key'] == 'YOUR_MAILGUN_API_KEY':
        print("❌ Mailgun API key not configured")
        return False
    
    if not MAILGUN_CONFIG['domain'] or MAILGUN_CONFIG['domain'] == 'YOUR_DOMAIN.mailgun.org':
        print("❌ Mailgun domain not configured")
        return False
    
    try:
        response = requests.post(
            MAILGUN_CONFIG['api_url'],
            auth=("api", MAILGUN_CONFIG['api_key']),
            data={
                "from": f"{MAILGUN_CONFIG['from_name']} <{MAILGUN_CONFIG['from_email']}>",
                "to": to_email,
                "subject": subject,
                "html": html_content
            },
            timeout=10
        )
        
        if response.status_code == 200:
            print(f"✅ Email sent successfully to {to_email}")
            return True
        else:
            print(f"❌ Failed to send email. Status: {response.status_code}, Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error sending email via Mailgun: {e}")
        return False


def send_bulk_emails_mailgun(recipients: List[str], subject: str, html_content: str) -> Dict:
    """
    Send bulk emails using Mailgun API
    
    Args:
        recipients: List of email addresses
        subject: Email subject
        html_content: HTML content
        
    Returns:
        dict: Summary of send results
    """
    results = {
        'sent': 0,
        'failed': 0,
        'errors': []
    }
    
    for email in recipients:
        if send_email_mailgun(email, subject, html_content):
            results['sent'] += 1
        else:
            results['failed'] += 1
            results['errors'].append(email)
        
        # Rate limiting: Mailgun allows 10k emails/hour on free tier
        # Add small delay to be safe
        time.sleep(0.1)
    
    return results


def generate_email_html(news_data: Dict) -> str:
    """Generate HTML email content from news data"""
    
    themes = news_data.get('themes', [])
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
                line-height: 1.6;
                color: #333;
                max-width: 600px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f5f5f5;
            }}
            .container {{
                background-color: white;
                border-radius: 8px;
                padding: 30px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .header {{
                text-align: center;
                margin-bottom: 30px;
                padding-bottom: 20px;
                border-bottom: 2px solid #4F46E5;
            }}
            .header h1 {{
                color: #4F46E5;
                margin: 0;
                font-size: 28px;
            }}
            .date {{
                color: #666;
                font-size: 14px;
                margin-top: 5px;
            }}
            .theme-section {{
                margin-bottom: 30px;
                padding: 20px;
                background-color: #f9fafb;
                border-radius: 6px;
                border-left: 4px solid #4F46E5;
            }}
            .theme-title {{
                color: #4F46E5;
                font-size: 18px;
                font-weight: 600;
                margin-bottom: 15px;
                text-transform: uppercase;
            }}
            .story-title {{
                font-size: 20px;
                font-weight: bold;
                margin-bottom: 10px;
                color: #1a1a1a;
            }}
            .story-title a {{
                color: #1a1a1a;
                text-decoration: none;
            }}
            .story-title a:hover {{
                color: #4F46E5;
            }}
            .story-description {{
                color: #555;
                margin-bottom: 10px;
            }}
            .story-meta {{
                font-size: 12px;
                color: #888;
                margin-bottom: 15px;
            }}
            .timeline {{
                margin-top: 15px;
                padding-top: 15px;
                border-top: 1px solid #ddd;
            }}
            .timeline-title {{
                font-weight: 600;
                color: #666;
                font-size: 14px;
                margin-bottom: 10px;
            }}
            .timeline-item {{
                margin-bottom: 10px;
                padding-left: 15px;
                border-left: 2px solid #ddd;
            }}
            .timeline-item a {{
                color: #4F46E5;
                text-decoration: none;
                font-size: 14px;
            }}
            .timeline-item a:hover {{
                text-decoration: underline;
            }}
            .timeline-date {{
                font-size: 12px;
                color: #888;
            }}
            .footer {{
                text-align: center;
                margin-top: 30px;
                padding-top: 20px;
                border-top: 1px solid #ddd;
                color: #888;
                font-size: 12px;
            }}
            .footer a {{
                color: #4F46E5;
                text-decoration: none;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🧠 Narrative AI News</h1>
                <p class="date">{datetime.now().strftime('%B %d, %Y')}</p>
            </div>
    """
    
    for theme in themes:
        story = theme.get('story', {})
        timeline = theme.get('timeline', [])
        
        html += f"""
            <div class="theme-section">
                <div class="theme-title">{theme.get('title', 'News')}</div>
                <div class="story-title">
                    <a href="{story.get('url', '#')}" target="_blank">{story.get('title', 'No title')}</a>
                </div>
                <div class="story-description">{story.get('description', '')}</div>
                <div class="story-meta">
                    Source: {story.get('source', 'Unknown')} | {story.get('publishedAt', '')}
                </div>
        """
        
        if timeline:
            html += """
                <div class="timeline">
                    <div class="timeline-title">Related Stories:</div>
            """
            for item in timeline:
                html += f"""
                    <div class="timeline-item">
                        <a href="{item.get('link', '#')}" target="_blank">{item.get('event', '')}</a>
                        <div class="timeline-date">{item.get('source', '')} - {item.get('date', '')}</div>
                    </div>
                """
            html += "</div>"
        
        html += "</div>"
    
    html += f"""
            <div class="footer">
                <p>You're receiving this because you subscribed to Narrative AI News</p>
                <p><a href="#">Unsubscribe</a> | <a href="#">Manage Preferences</a></p>
            </div>
        </div>
    </body>
    </html>
    """
    
    return html


def send_daily_digest():
    """Send daily news digest to all active subscribers"""
    subscribers = load_subscribers()
    active_subscribers = [s['email'] for s in subscribers if s.get('active', True)]
    
    if not active_subscribers:
        print("📭 No active subscribers")
        return
    
    try:
        # Fetch current news for digest
        themes_data = []
        for theme_name in ['technology', 'business', 'health', 'science']:
            articles = rag_system.fetch_top_headlines(category=theme_name if theme_name != 'science' else 'technology')
            
            if articles:
                main_article = articles[0]
                timeline = []
                for rel_article in articles[1:4]:
                    try:
                        timeline.append({
                            'date': format_date(rel_article['publishedAt']),
                            'event': rel_article.get('title', ''),
                            'source': rel_article.get('source', {}).get('name', 'Unknown'),
                            'link': rel_article.get('url', '#')
                        })
                    except:
                        pass
                
                themes_data.append({
                    'type': rag_system.classify_theme(main_article),
                    'title': theme_name.capitalize(),
                    'story': {
                        'title': main_article.get('title', ''),
                        'description': main_article.get('description', ''),
                        'url': main_article.get('url', ''),
                        'source': main_article.get('source', {}).get('name', 'Unknown'),
                        'publishedAt': main_article.get('publishedAt', '')
                    },
                    'timeline': timeline
                })
        
        news_data = {'themes': themes_data}
        html_content = generate_email_html(news_data)
        subject = f"Your Daily News Digest - {datetime.now().strftime('%B %d, %Y')}"
        
        # Send to all subscribers
        results = send_bulk_emails_mailgun(active_subscribers, subject, html_content)
        
        print(f"📧 Daily digest sent: {results['sent']} successful, {results['failed']} failed")
        
    except Exception as e:
        print(f"❌ Error sending daily digest: {e}")


def update_email_schedule(hour: int, minute: int) -> bool:
    """Update the scheduled time for daily email digest"""
    if not scheduler:
        return False
    
    try:
        # Remove existing job if any
        if scheduler.get_job('daily_news_digest'):
            scheduler.remove_job('daily_news_digest')
        
        # Add new job
        scheduler.add_job(
            func=send_daily_digest,
            trigger=CronTrigger(hour=hour, minute=minute),
            id='daily_news_digest',
            name='Daily News Digest',
            replace_existing=True
        )
        
        print(f"✅ Email schedule updated to {hour:02d}:{minute:02d} daily")
        return True
        
    except Exception as e:
        print(f"❌ Error updating schedule: {e}")
        return False


# Copy the rest of the classes from original file
class ClaudeRateLimiter:
    """Rate limiter for Claude API calls to avoid 429 errors"""
    
    def __init__(self, max_calls_per_minute=4):
        self.max_calls = max_calls_per_minute
        self.calls = []
        self.cache = {}
        
    def can_call(self) -> bool:
        now = time.time()
        self.calls = [call_time for call_time in self.calls if now - call_time < 60]
        return len(self.calls) < self.max_calls
    
    def record_call(self):
        self.calls.append(time.time())
    
    def wait_if_needed(self):
        while not self.can_call():
            time.sleep(1)
    
    def get_cached(self, key: str):
        return self.cache.get(key)
    
    def set_cached(self, key: str, value: str):
        if len(self.cache) > 100:
            keys_to_remove = list(self.cache.keys())[:20]
            for k in keys_to_remove:
                del self.cache[k]
        self.cache[key] = value


claude_rate_limiter = ClaudeRateLimiter()


class NewsRAGSystem:
    """RAG (Retrieval-Augmented Generation) system for news analysis"""
    
    def __init__(self):
        self.articles_cache = []
        self.embeddings_cache = []
        
    def fetch_news(self, query: str, days_back: int = 7) -> List[Dict]:
        """Fetch news from NewsAPI with caching"""
        cache_key = f"news_{query}_{days_back}"
        
        if hasattr(self, 'news_cache') and cache_key in self.news_cache:
            cached_time, cached_data = self.news_cache[cache_key]
            if time.time() - cached_time < 300:
                return cached_data
        
        from_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
        
        url = 'https://newsapi.org/v2/everything'
        params = {
            'q': query,
            'from': from_date,
            'sortBy': 'relevancy',
            'language': 'en',
            'apiKey': NEWS_API_KEY,
            'pageSize': 10
        }
        
        try:
            time.sleep(0.5)
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            articles = data.get('articles', [])
            
            if not hasattr(self, 'news_cache'):
                self.news_cache = {}
            self.news_cache[cache_key] = (time.time(), articles)
            
            return articles
            
        except Exception as e:
            print(f"❌ Error fetching news: {e}")
            return []
    
    def fetch_top_headlines(self, category: str = None) -> List[Dict]:
        """Fetch top headlines"""
        cache_key = f"headlines_{category}"
        
        if hasattr(self, 'news_cache') and cache_key in self.news_cache:
            cached_time, cached_data = self.news_cache[cache_key]
            if time.time() - cached_time < 300:
                return cached_data
        
        url = 'https://newsapi.org/v2/top-headlines'
        params = {
            'country': 'us',
            'language': 'en',
            'apiKey': NEWS_API_KEY,
            'pageSize': 10
        }
        
        if category:
            params['category'] = category
        
        try:
            time.sleep(0.5)
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            articles = data.get('articles', [])
            
            if not hasattr(self, 'news_cache'):
                self.news_cache = {}
            self.news_cache[cache_key] = (time.time(), articles)
            
            return articles
            
        except Exception as e:
            print(f"❌ Error fetching headlines: {e}")
            return []
    
    def classify_theme(self, article: Dict) -> str:
        """Classify article theme"""
        text = f"{article.get('title', '')} {article.get('description', '')}".lower()
        
        for theme, keywords in THEMES.items():
            if any(keyword.lower() in text for keyword in keywords):
                return theme
        
        return 'general'
    
    def generate_ai_summary(self, article: Dict, related_articles: List[Dict] = None) -> str:
        """Generate AI summary using Claude"""
        if not anthropic_client:
            return f"Main story from {article.get('source', {}).get('name', 'Unknown')}"
        
        cache_key = f"summary_{article.get('title', '')[:50]}"
        cached = claude_rate_limiter.get_cached(cache_key)
        if cached:
            return cached
        
        try:
            claude_rate_limiter.wait_if_needed()
            
            context = f"Title: {article.get('title', '')}\n"
            context += f"Description: {article.get('description', '')}\n"
            
            if related_articles:
                context += "\nRelated stories:\n"
                for i, rel in enumerate(related_articles[:2], 1):
                    context += f"{i}. {rel.get('title', '')}\n"
            
            message = anthropic_client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=200,
                messages=[{
                    "role": "user",
                    "content": f"Provide a brief 2-sentence summary of this news story:\n\n{context}"
                }]
            )
            
            claude_rate_limiter.record_call()
            summary = message.content[0].text.strip()
            claude_rate_limiter.set_cached(cache_key, summary)
            
            return summary
            
        except Exception as e:
            print(f"Error generating AI summary: {e}")
            return f"Story from {article.get('source', {}).get('name', 'Unknown')}"
    
    def extract_key_points(self, article: Dict) -> List[str]:
        """Extract key points from article"""
        description = article.get('description', '')
        if not description:
            return []
        
        sentences = description.split('.')
        return [s.strip() + '.' for s in sentences[:2] if len(s.strip()) > 20]


def format_date(date_str: str) -> str:
    """Format ISO date string to readable format"""
    try:
        dt = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
        return dt.strftime('%b %d, %Y')
    except:
        return date_str


# Initialize RAG system
rag_system = NewsRAGSystem()


# API ENDPOINTS

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'features': {
            'embeddings': EMBEDDINGS_AVAILABLE,
            'scheduler': SCHEDULER_AVAILABLE,
            'ai_summaries': anthropic_client is not None,
            'mailgun': MAILGUN_CONFIG['enabled']
        }
    })


@app.route('/api/digest/<period>', methods=['GET'])
def get_digest(period):
    """Get news digest for specified period"""
    days_map = {'daily': 1, 'weekly': 7, 'monthly': 30}
    days = days_map.get(period, 7)
    
    themes_data = []
    for theme_name, keywords in THEMES.items():
        query = ' OR '.join(keywords[:3])
        articles = rag_system.fetch_news(query, days_back=days)
        
        if articles:
            main_article = articles[0]
            timeline = []
            
            for article in articles[1:4]:
                timeline.append({
                    'date': format_date(article.get('publishedAt', '')),
                    'event': article.get('title', ''),
                    'source': article.get('source', {}).get('name', 'Unknown')
                })
            
            themes_data.append({
                'type': theme_name,
                'story': {
                    'title': main_article.get('title', ''),
                    'description': main_article.get('description', ''),
                    'url': main_article.get('url', ''),
                    'urlToImage': main_article.get('urlToImage', ''),
                    'source': main_article.get('source', {}).get('name', 'Unknown'),
                    'publishedAt': format_date(main_article.get('publishedAt', ''))
                },
                'timeline': timeline,
                'aiSummary': rag_system.generate_ai_summary(main_article, articles[1:3])
            })
    
    return jsonify({
        'period': period,
        'themes': themes_data,
        'generated_at': datetime.now().isoformat()
    })


# EMAIL ENDPOINTS

@app.route('/api/email/subscribe', methods=['POST'])
def subscribe_email():
    """Subscribe to daily email digest"""
    data = request.get_json()
    email = data.get('email', '').strip().lower()
    
    if not email or '@' not in email:
        return jsonify({'error': 'Valid email address required'}), 400
    
    subscribers = load_subscribers()
    for sub in subscribers:
        if sub['email'] == email:
            if sub.get('active', True):
                return jsonify({'message': 'Email already subscribed'}), 200
            else:
                sub['active'] = True
                save_subscribers(subscribers)
                return jsonify({'message': 'Subscription reactivated'})
    
    subscribers.append({
        'email': email,
        'subscribed_at': datetime.now().isoformat(),
        'active': True
    })
    save_subscribers(subscribers)
    return jsonify({'message': 'Successfully subscribed to daily news digest'})


@app.route('/api/email/unsubscribe', methods=['POST'])
def unsubscribe_email():
    """Unsubscribe from daily email digest"""
    data = request.get_json()
    email = data.get('email', '').strip().lower()
    
    if not email:
        return jsonify({'error': 'Email address required'}), 400
    
    subscribers = load_subscribers()
    for sub in subscribers:
        if sub['email'] == email:
            sub['active'] = False
            save_subscribers(subscribers)
            return jsonify({'message': 'Successfully unsubscribed'})
    
    return jsonify({'error': 'Email not found'}), 404


@app.route('/api/email/schedule', methods=['POST'])
def set_email_schedule():
    """Set the daily email schedule"""
    data = request.get_json()
    hour = data.get('hour', 20)
    minute = data.get('minute', 0)
    
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return jsonify({'error': 'Invalid time format'}), 400
    
    if update_email_schedule(hour, minute):
        return jsonify({
            'message': f'Email schedule updated to {hour:02d}:{minute:02d} daily',
            'hour': hour,
            'minute': minute
        })
    else:
        return jsonify({'error': 'Scheduler not available'}), 500


@app.route('/api/email/schedule', methods=['GET'])
def get_email_schedule():
    """Get current email schedule"""
    if not scheduler:
        return jsonify({'scheduled': False, 'hour': 20, 'minute': 0})
    
    for job in scheduler.get_jobs():
        if job.id == 'daily_news_digest':
            trigger = job.trigger
            if hasattr(trigger, 'fields'):
                hour = trigger.fields[3].expressions[0].first if trigger.fields[3].expressions else 20
                minute = trigger.fields[4].expressions[0].first if trigger.fields[4].expressions else 0
                return jsonify({
                    'scheduled': True,
                    'hour': hour,
                    'minute': minute,
                    'next_run': job.next_run_time.isoformat() if job.next_run_time else None
                })
    
    return jsonify({'scheduled': False, 'hour': 20, 'minute': 0})


@app.route('/api/email/send-now', methods=['POST'])
def send_email_now():
    """Send email immediately with current news digest"""
    data = request.get_json()
    email = data.get('email', '').strip()
    
    if not email or '@' not in email:
        return jsonify({'error': 'Valid email address required'}), 400
    
    try:
        themes_data = []
        for theme_name in ['technology', 'business', 'health', 'science']:
            articles = rag_system.fetch_top_headlines(category=theme_name if theme_name != 'science' else 'technology')
            
            if articles:
                main_article = articles[0]
                timeline = []
                for rel_article in articles[1:4]:
                    try:
                        timeline.append({
                            'date': format_date(rel_article['publishedAt']),
                            'event': rel_article.get('title', ''),
                            'source': rel_article.get('source', {}).get('name', 'Unknown'),
                            'link': rel_article.get('url', '#')
                        })
                    except:
                        pass
                
                themes_data.append({
                    'type': rag_system.classify_theme(main_article),
                    'title': theme_name.capitalize(),
                    'story': {
                        'title': main_article.get('title', ''),
                        'description': main_article.get('description', ''),
                        'url': main_article.get('url', ''),
                        'source': main_article.get('source', {}).get('name', 'Unknown'),
                        'publishedAt': main_article.get('publishedAt', '')
                    },
                    'timeline': timeline
                })
        
        news_data = {'themes': themes_data}
        html_content = generate_email_html(news_data)
        
        if send_email_mailgun(email, f"Your News Digest - {datetime.now().strftime('%B %d, %Y')}", html_content):
            return jsonify({'message': 'Email sent successfully'})
        else:
            return jsonify({'error': 'Failed to send email'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/email/subscribers', methods=['GET'])
def get_subscribers():
    """Get list of subscribers"""
    subscribers = load_subscribers()
    active_subscribers = [s for s in subscribers if s.get('active', True)]
    
    return jsonify({
        'total': len(subscribers),
        'active': len(active_subscribers),
        'subscribers': active_subscribers
    })


@app.route('/api/email/test-mailgun', methods=['POST'])
def test_mailgun():
    """Test Mailgun configuration"""
    data = request.get_json()
    test_email = data.get('email', MAILGUN_CONFIG['from_email'])
    
    html = """
    <html>
    <body style="font-family: Arial, sans-serif; padding: 20px;">
        <h2 style="color: #4F46E5;">🎉 Mailgun Test Email</h2>
        <p>If you're reading this, your Mailgun configuration is working correctly!</p>
        <p><strong>Configuration:</strong></p>
        <ul>
            <li>Domain: {domain}</li>
            <li>From: {from_email}</li>
        </ul>
    </body>
    </html>
    """.format(
        domain=MAILGUN_CONFIG['domain'],
        from_email=MAILGUN_CONFIG['from_email']
    )
    
    if send_email_mailgun(test_email, "Mailgun Test Email", html):
        return jsonify({
            'success': True,
            'message': f'Test email sent successfully to {test_email}',
            'config': {
                'domain': MAILGUN_CONFIG['domain'],
                'from_email': MAILGUN_CONFIG['from_email'],
                'enabled': MAILGUN_CONFIG['enabled']
            }
        })
    else:
        return jsonify({
            'success': False,
            'error': 'Failed to send test email. Check your Mailgun configuration.'
        }), 500


if __name__ == '__main__':
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║           🧠 Narrative AI - RAG Backend Server              ║
    ║              with MAILGUN Email Integration                  ║
    ╚══════════════════════════════════════════════════════════════╝
    
    🚀 Features:
       ✓ Real-time news fetching
       ✓ Vector embeddings for semantic search
       ✓ AI-powered summarization
       ✓ Context scoring with RAG
       ✓ Timeline generation
       ✓ 📧 Mailgun email automation
       ✓ 📅 Configurable delivery times
       ✓ 📨 Send email on-demand
    
    📡 Endpoints:
       GET  /api/health              - Health check
       GET  /api/digest/<period>     - Get news digest
       POST /api/email/subscribe     - Subscribe to emails
       POST /api/email/schedule      - Set delivery time
       POST /api/email/send-now      - Send email immediately
       POST /api/email/test-mailgun  - Test Mailgun config
    
    ⚙️  Mailgun Status: {'✅ ENABLED' if MAILGUN_CONFIG['enabled'] else '❌ DISABLED'}
    📧 Domain: {MAILGUN_CONFIG['domain']}
    
    🌐 Starting server...
    """)
    
    if scheduler:
        update_email_schedule(20, 0)
    
    app.run(debug=True, host='0.0.0.0', port=5000)