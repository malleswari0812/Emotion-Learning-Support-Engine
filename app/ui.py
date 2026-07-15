"""
UI Module for Emotion Detection & Personalized Learning Support Engine.

Provides UI templates, custom CSS injectors, headers, footers, 
and component renderers for Streamlit.
"""

import streamlit as st

def apply_custom_css() -> None:
    """
    Injects custom CSS to give the application a premium, modern design.
    Features: Google Fonts integration (Outfit & Inter), Glassmorphism cards,
    gradient borders, polished metrics, and responsive flex grids.
    """
    st.markdown(
        """
        <style>
        /* Import premium fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap');

        /* Set up standard font styling and layout backgrounds */
        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif;
        }
        
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
        }

        /* Glassmorphism styling for cards */
        .glass-card {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }

        .glass-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.3);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }

        /* Modern Gradient Title Banner */
        .header-container {
            background: linear-gradient(135deg, #4f46e5 0%, #06b6d4 100%);
            border-radius: 16px;
            padding: 40px 30px;
            margin-bottom: 30px;
            color: white;
            text-align: center;
            box-shadow: 0 10px 25px -5px rgba(79, 70, 229, 0.4);
        }
        
        .header-title {
            font-size: 2.8rem;
            font-weight: 800;
            margin: 0;
            color: #ffffff;
            text-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .header-subtitle {
            font-size: 1.25rem;
            font-weight: 400;
            opacity: 0.9;
            margin-top: 10px;
            color: #e0e7ff;
        }

        /* Feature Card Grid Layout */
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }

        .feature-card {
            background: #1e293b;
            border-radius: 12px;
            padding: 20px;
            border-left: 5px solid #6366f1;
            transition: all 0.3s ease;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        }
        
        .feature-card:hover {
            transform: translateY(-3px);
            border-left-color: #06b6d4;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
        }

        .feature-icon {
            font-size: 2rem;
            margin-bottom: 12px;
        }

        .feature-title {
            font-size: 1.2rem;
            color: #f8fafc;
            margin-bottom: 8px;
            font-weight: 600;
        }

        .feature-desc {
            font-size: 0.9rem;
            color: #94a3b8;
            line-height: 1.5;
        }

        /* Call-to-action styled output blocks */
        .emotion-badge {
            display: inline-block;
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 0.9rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 15px;
        }

        .badge-confused { background-color: #f59e0b; color: #1e1b4b; }
        .badge-frustrated { background-color: #ef4444; color: #ffffff; }
        .badge-curious { background-color: #3b82f6; color: #ffffff; }
        .badge-confident { background-color: #10b981; color: #022c22; }
        .badge-bored { background-color: #6b7280; color: #ffffff; }

        /* Premium footer design */
        .premium-footer {
            margin-top: 60px;
            padding: 20px 0;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
            text-align: center;
            font-size: 0.85rem;
            color: #64748b;
        }

        .premium-footer a {
            color: #6366f1;
            text-decoration: none;
        }
        
        .premium-footer a:hover {
            text-decoration: underline;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def render_header(title: str, subtitle: str) -> None:
    """
    Renders the custom styled page header banner.
    
    Args:
        title (str): Title text.
        subtitle (str): Subtitle text.
    """
    st.markdown(
        f"""
        <div class="header-container">
            <h1 class="header-title">{title}</h1>
            <p class="header-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_feature_card(title: str, description: str, icon: str, border_color: str = "#6366f1") -> None:
    """
    Renders a feature card using the custom CSS.
    
    Args:
        title (str): Card heading.
        description (str): Card body paragraph.
        icon (str): Emoji or icon character.
        border_color (str): Hex color code for left border accent.
    """
    st.markdown(
        f"""
        <div class="feature-card" style="border-left-color: {border_color};">
            <div class="feature-icon">{icon}</div>
            <div class="feature-title">{title}</div>
            <div class="feature-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_footer() -> None:
    """
    Renders the modern signature application footer.
    """
    st.markdown(
        """
        <div class="premium-footer">
            <p>🎓 Emotion Detection & Personalized Learning Support Engine</p>
            <p>Built using Streamlit, PyTorch, Hugging Face Transformers and Google Gemini.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

def get_emotion_badge_html(emotion: str) -> str:
    """
    Helper to get the custom-styled badge for an emotion.
    
    Args:
        emotion (str): Emotion label ('Confused', 'Frustrated', 'Curious', 'Confident', 'Bored').
        
    Returns:
        str: HTML representation of the badge.
    """
    emotion_lower = emotion.lower()
    badge_class = f"badge-{emotion_lower}"
    return f'<span class="emotion-badge {badge_class}">{emotion}</span>'
