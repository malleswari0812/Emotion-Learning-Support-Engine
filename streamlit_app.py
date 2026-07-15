"""
Streamlit Application Entrypoint for Emotion Detection & Personalized Learning Support Engine.

Constructs the visual dashboard, sidebar navigation, page routing, 
and integrates predictor, gemini, and analytics modules.
Handles user inputs, model selections, probability charts, Gemini guidance regeneration,
interaction logs history management, and CSV/Markdown exports.
"""

import os
import random
import pandas as pd
import streamlit as st
import plotly.express as px
from datetime import datetime

# Import application modules
from app.config import get_config_summary, LOGS_DIR
from app.logger import get_logger
from app.ui import (
    apply_custom_css, 
    render_header, 
    render_footer, 
    render_feature_card, 
    get_emotion_badge_html
)
from app.utils import log_interaction
from app.predictor import EmotionPredictor
from app.gemini_engine import GeminiLearningSupportEngine
from app.analytics import (
    load_history_dataframe,
    generate_mock_history_data, 
    plot_emotion_distribution, 
    plot_emotion_timeline, 
    plot_study_time_by_emotion,
    plot_model_usage,
    plot_confidence_distribution,
    generate_wordcloud_image,
    EMOTION_COLORS
)

logger = get_logger(__name__)

# Set Streamlit page config
st.set_page_config(
    page_title="Emotion Detection & Personalized Learning Support Engine",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State Variables
if "history" not in st.session_state:
    st.session_state.history = generate_mock_history_data(n_records=80)

# Session state fields for current active prediction
if "active_query" not in st.session_state:
    st.session_state.active_query = ""
if "active_emotion" not in st.session_state:
    st.session_state.active_emotion = ""
if "active_confidence" not in st.session_state:
    st.session_state.active_confidence = 0.0
if "active_probabilities" not in st.session_state:
    st.session_state.active_probabilities = {}
if "active_plan" not in st.session_state:
    st.session_state.active_plan = ""
if "active_model" not in st.session_state:
    st.session_state.active_model = ""

# Inject custom styling
apply_custom_css()

# Sidebar Header
st.sidebar.markdown(
    """
    <div style="text-align: center; margin-bottom: 20px;">
        <h2 style="color: #6366f1; margin: 0; font-size: 1.6rem;">🎓 Emotion Engine</h2>
        <p style="color: #94a3b8; font-size: 0.85rem; margin-top: 5px;">AI Learning Companion</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Screen Navigation
navigation = st.sidebar.radio(
    "Navigate Project",
    ["Home", "Emotion Detection", "Analytics", "History Log", "About"],
    label_visibility="collapsed"
)

# Model Selection
st.sidebar.markdown("---")
st.sidebar.subheader("🤖 Model Selection")
model_choice = st.sidebar.selectbox(
    "Active Predictor Model:",
    ["BiLSTM (PyTorch)", "BERT (Transformer)", "Rule-Based Mock"],
    index=0
)
model_type_mapping = {
    "BiLSTM (PyTorch)": "bilstm",
    "BERT (Transformer)": "bert",
    "Rule-Based Mock": "mock"
}
selected_model_type = model_type_mapping[model_choice]

# Cache engine resources
@st.cache_resource
def load_predictor(model_type: str) -> EmotionPredictor:
    return EmotionPredictor(model_type=model_type)

@st.cache_resource
def load_gemini_engine() -> GeminiLearningSupportEngine:
    return GeminiLearningSupportEngine()

# Instantiate loaded resources
predictor = load_predictor(selected_model_type)
gemini_engine = load_gemini_engine()

# Sidebar Configuration Expander
st.sidebar.markdown("---")
with st.sidebar.expander("⚙️ System Configuration"):
    config_summary = get_config_summary()
    st.write(f"**Root Path:** `{config_summary['PROJECT_ROOT'].split('/')[-1] if '/' in config_summary['PROJECT_ROOT'] else config_summary['PROJECT_ROOT'].split('\\')[-1]}`")
    st.write(f"**Gemini Configured:** `{'Yes' if config_summary['GEMINI_API_KEY_CONFIGURED'] else 'No'}`")
    st.write(f"**Model Type:** `{selected_model_type.upper()}`")
    st.write(f"**Model Loaded:** `{'Yes' if predictor.is_loaded else 'No (Mock Fallback)'}`")

# Page Routing
if navigation == "Home":
    render_header(
        title="🎓 Emotion Detection & Personalized Learning Support Engine",
        subtitle="AI-powered emotion-aware study companion"
    )

    st.markdown(
        """
        ### 🌟 Welcome to the Future of Learning
        Traditional education platforms ignore how a student feels. The **Emotion Detection & Personalized Learning Support Engine** 
        bridges this gap. By detecting emotional cues like **Confusion**, **Frustration**, or **Boredom** in a student's study queries, 
        our system adapts its explanation strategy in real time. Powered by deep learning classification and Google's Gemini API, 
        it turns academic struggles into guided breakthroughs.
        
        ---
        """
    )

    st.markdown("### 🛠️ Core Capabilities")
    
    col1, col2 = st.columns(2)
    with col1:
        render_feature_card(
            title="Emotion Detection",
            description="Analyzes study descriptions and forum posts using custom BiLSTM and BERT models to detect 5 distinct emotional states (Confused, Frustrated, Curious, Confident, Bored).",
            icon="🧠",
            border_color="#ef4444"
        )
        render_feature_card(
            title="Gemini AI Guidance",
            description="Dynamically alters educational response styles. Serves simple analogies to confused students, encouraging debugging steps to frustrated students, and masterclass challenges to confident ones.",
            icon="🤖",
            border_color="#3b82f6"
        )
    with col2:
        render_feature_card(
            title="Analytics Dashboard",
            description="Visualizes historical emotional changes, study time mappings, and concept clouds. Empowers educators to track student engagement levels over time.",
            icon="📈",
            border_color="#10b981"
        )
        render_feature_card(
            title="History Tracking",
            description="Persists user inquiries, predicted scores, and generated plans to analyze progression and build a personalized profile.",
            icon="💾",
            border_color="#f59e0b"
        )

    st.markdown("---")
    st.markdown("### 📊 Model Architecture Comparison")
    
    comp1, comp2 = st.columns(2)
    with comp1:
        st.markdown(
            """
            <div class="glass-card">
                <h4>🧱 Custom PyTorch BiLSTM</h4>
                <p style="font-size: 0.9rem; color: #94a3b8;">Lightweight & Fast Classification</p>
                <ul>
                    <li>Custom bidirectional LSTM layers with embedding layers</li>
                    <li>Highly optimized for low latency inference tasks</li>
                    <li>Easily trained on local CPU or small instances</li>
                    <li>Best for rapid deployment and edge devices</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with comp2:
        st.markdown(
            """
            <div class="glass-card">
                <h4>🚀 Hugging Face BERT Transformer</h4>
                <p style="font-size: 0.9rem; color: #94a3b8;">High Accuracy Semantic Understanding</p>
                <ul>
                    <li>Pre-trained <code>bert-base-uncased</code> fine-tuning</li>
                    <li>Excellent semantic context and syntax understanding</li>
                    <li>Robust to spelling errors and complex sentence structures</li>
                    <li>Best for handling complex natural language problems</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    render_footer()

elif navigation == "Emotion Detection":
    render_header(
        title="🧠 Emotion Detection & Tutoring",
        subtitle=f"Running Inference via: {model_choice}"
    )

    if not predictor.is_loaded and selected_model_type != "mock":
        st.info(
            f"ℹ️ **Model Checkpoint Not Found:** The app is running in **Mock Fallback Mode** for {model_choice} "
            f"because weights have not been trained or saved under `models/saved_models/` yet."
        )

    if not gemini_engine.is_active:
        st.warning(
            "⚠️ **Gemini API Key Missing:** Google Gemini is running in **Mock Fallback Mode**. "
            "Please configure your API key in `.env` inside the project root for live tutoring guidance."
        )

    st.markdown("#### 💬 Tell us what you are studying or stuck on:")
    
    student_query = st.text_area(
        "Describe your problem in detail (e.g., 'I am unable to understand recursion', 'I am so frustrated with this segmentation fault bug'):",
        height=120,
        placeholder="Type your study problem here..."
    )

    col_btn, col_empty = st.columns([1, 4])
    with col_btn:
        process_btn = st.button("🚀 Analyze & Generate Plan", use_container_width=True)

    if process_btn:
        if student_query.strip() == "":
            st.warning("⚠️ Please type a question or topic before processing.")
        else:
            with st.spinner("🧠 Analyzing text patterns and generating learning steps..."):
                try:
                    # Run actual model prediction (with fallback check internally)
                    result = predictor.predict_emotion(student_query)
                    detected_emotion = result["predicted_emotion"]
                    confidence_score = result["confidence_score"]
                    probabilities = result["probabilities"]

                    # Generate support text using Google Gemini (sends input, emotion, confidence)
                    support_plan = gemini_engine.generate_support(
                        problem=student_query,
                        emotion=detected_emotion,
                        confidence=confidence_score
                    )

                    # Store active states in Session State
                    st.session_state.active_query = student_query
                    st.session_state.active_emotion = detected_emotion
                    st.session_state.active_confidence = confidence_score
                    st.session_state.active_probabilities = probabilities
                    st.session_state.active_plan = support_plan
                    st.session_state.active_model = model_choice

                    # Calculate study session duration
                    study_time = 10
                    if detected_emotion == "Frustrated":
                        study_time = 45
                    elif detected_emotion == "Confused":
                        study_time = 35
                    elif detected_emotion == "Curious":
                        study_time = 30
                    elif detected_emotion == "Confident":
                        study_time = 15

                    # Store in historical analytics session state
                    new_entry = {
                        "timestamp": datetime.now(),
                        "topic": student_query[:50] + ("..." if len(student_query) > 50 else ""),
                        "predicted_emotion": detected_emotion,
                        "confidence": confidence_score,
                        "study_time_mins": study_time
                    }
                    st.session_state.history = pd.concat([
                        st.session_state.history,
                        pd.DataFrame([new_entry])
                    ], ignore_index=True)

                    # Log interaction to data/logs/history.csv
                    log_interaction(
                        student_input=student_query,
                        predicted_emotion=detected_emotion,
                        confidence=confidence_score,
                        selected_model=model_choice,
                        gemini_response=support_plan
                    )
                    st.toast("🎉 Analysis and Study Plan generated successfully!", icon="✅")

                except Exception as e:
                    st.error(f"❌ System encountered an error: {e}")
                    logger.error(f"Error during Streamlit execution loop: {e}", exc_info=True)

    # Render results from session state if populated
    if st.session_state.active_query:
        st.markdown("---")
        res_col1, res_col2 = st.columns([2, 3])

        with res_col1:
            st.markdown("### 📊 Emotion Classification")
            
            # Show main badge
            badge_html = get_emotion_badge_html(st.session_state.active_emotion)
            st.markdown(
                f"""
                <div style='background: #1e293b; padding: 20px; border-radius: 12px; margin-bottom: 20px;'>
                    <p style='color:#94a3b8; font-size: 0.9rem; margin-bottom: 5px;'>Primary Detected Emotion:</p>
                    {badge_html}
                    <p style='color:#f8fafc; font-size: 1.1rem; margin-top: 10px;'>
                        Confidence: <b>{st.session_state.active_confidence*100:.1f}%</b>
                    </p>
                    <p style='color:#64748b; font-size: 0.8rem; margin-top: 5px;'>
                        Model: {st.session_state.active_model}
                    </p>
                </div>
                """, 
                unsafe_allow_html=True
            )

            # Class probability plot
            st.markdown("**Model Probability Distribution:**")
            prob_df = pd.DataFrame({
                "Emotion": list(st.session_state.active_probabilities.keys()),
                "Probability": list(st.session_state.active_probabilities.values())
            }).sort_values(by="Probability", ascending=True)

            fig = px.bar(
                prob_df,
                x="Probability",
                y="Emotion",
                orientation="h",
                color="Emotion",
                color_discrete_map=EMOTION_COLORS,
                text="Probability"
            )
            fig.update_traces(texttemplate='%{text:.2f}', textposition='outside')
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#f8fafc'),
                xaxis=dict(showgrid=False, range=[0, 1.1]),
                yaxis=dict(showgrid=False),
                showlegend=False,
                height=280,
                margin=dict(l=0, r=0, t=10, b=10)
            )
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

        with res_col2:
            st.markdown("### 💡 Empathetic AI Tutor Guidance")
            
            # Display Gemini response inside a professional card
            st.markdown(
                f"""
                <div class="glass-card" style="background-color: #0f172a; border-left: 5px solid #6366f1;">
                    {st.session_state.active_plan}
                </div>
                """,
                unsafe_allow_html=True
            )

            col_act1, col_act2 = st.columns(2)
            with col_act1:
                # Regenerate Guidance Button
                regen_btn = st.button("🔄 Regenerate Tutor Guidance", use_container_width=True)
                if regen_btn:
                    with st.spinner("Requesting a fresh tutoring perspective from Gemini..."):
                        fresh_plan = gemini_engine.generate_support(
                            problem=st.session_state.active_query,
                            emotion=st.session_state.active_emotion,
                            confidence=st.session_state.active_confidence
                        )
                        st.session_state.active_plan = fresh_plan
                        
                        # Log this new interaction to history.csv
                        log_interaction(
                            student_input=st.session_state.active_query,
                            predicted_emotion=st.session_state.active_emotion,
                            confidence=st.session_state.active_confidence,
                            selected_model=st.session_state.active_model,
                            gemini_response=fresh_plan
                        )
                        st.toast("🔄 Fresh guidance plan compiled!", icon="ℹ️")
                        st.rerun()

            with col_act2:
                # Export Guidance Plan Button
                st.download_button(
                    label="💾 Export Study Plan (.md)",
                    data=st.session_state.active_plan,
                    file_name="gemini_learning_plan.md",
                    mime="text/markdown",
                    use_container_width=True
                )

    render_footer()

elif navigation == "Analytics":
    render_header(
        title="📈 Learning Analytics Dashboard",
        subtitle="Track historical engagement and student behavior"
    )

    # Sync history directly from history.csv if populated, otherwise use mock history
    real_history = load_history_dataframe()
    if not real_history.empty:
        history_df = real_history
        is_mock_data = False
    else:
        history_df = st.session_state.history
        is_mock_data = True

    if is_mock_data:
        st.info("ℹ️ Displaying mock demonstration data. Submit queries in 'Emotion Detection' to build real history stats.")

    if history_df.empty:
        st.info("No interactive history found. Process some topics under 'Emotion Detection' first.")
    else:
        total_interactions = len(history_df)
        most_common_emotion = history_df["predicted_emotion"].mode()[0]
        avg_confidence = history_df["confidence"].mean() * 100
        total_study_time = history_df["study_time_mins"].sum()

        st.markdown("### 📊 Engagement Indicators")
        stat1, stat2, stat3, stat4 = st.columns(4)
        with stat1:
            st.metric("Total Interventions", total_interactions)
        with stat2:
            st.metric("Dominant Emotion", most_common_emotion)
        with stat3:
            st.metric("Average Model Confidence", f"{avg_confidence:.1f}%")
        with stat4:
            st.metric("Accumulated Study Time", f"{total_study_time} min")

        st.markdown("---")

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            donut_fig = plot_emotion_distribution(history_df)
            st.plotly_chart(donut_fig, use_container_width=True)

        with col_c2:
            bar_fig = plot_study_time_by_emotion(history_df)
            st.plotly_chart(bar_fig, use_container_width=True)

        st.markdown("---")

        col_a1, col_a2 = st.columns(2)
        with col_a1:
            usage_fig = plot_model_usage(history_df)
            st.plotly_chart(usage_fig, use_container_width=True)
        with col_a2:
            conf_fig = plot_confidence_distribution(history_df)
            st.plotly_chart(conf_fig, use_container_width=True)

        st.markdown("---")

        timeline_fig = plot_emotion_timeline(history_df)
        st.plotly_chart(timeline_fig, use_container_width=True)

        st.markdown("---")

        col_w1, col_w2 = st.columns([1, 1])
        with col_w1:
            st.markdown("### ☁️ Study Topic Concept Cloud")
            try:
                wc_fig = generate_wordcloud_image(history_df)
                st.pyplot(wc_fig)
            except Exception as e:
                st.warning(f"Unable to generate Word Cloud: {e}")
        
        with col_w2:
            st.markdown("### 📋 Recent Interactions")
            display_df = history_df.copy()
            display_df["timestamp"] = pd.to_datetime(display_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
            display_df = display_df.sort_values(by="timestamp", ascending=False)
            
            st.dataframe(
                display_df[["timestamp", "topic", "predicted_emotion", "confidence"]].head(10),
                use_container_width=True,
                hide_index=True
            )

    render_footer()

elif navigation == "History Log":
    render_header(
        title="💾 Database History Logs",
        subtitle="Manage and view past tutoring session reports"
    )

    history_df = load_history_dataframe()
    
    if history_df.empty:
        st.info("ℹ️ **Database Empty:** No interactions have been logged yet. Go to **Emotion Detection** to run your first plan!")
    else:
        st.markdown("### 🔍 Select Interaction Entry to View Details:")
        
        # Format index selection strings
        selection_options = []
        for idx, row in history_df.iterrows():
            ts = pd.to_datetime(row["Timestamp"]).strftime("%Y-%m-%d %H:%M")
            trunc_input = row["Student Input"][:45] + ("..." if len(row["Student Input"]) > 45 else "")
            selection_options.append(f"[{idx}] {ts} | {row['Predicted Emotion']} | {trunc_input}")
            
        selected_option = st.selectbox(
            "Select past log:",
            selection_options,
            index=0
        )
        
        # Parse selected index
        selected_idx = int(selected_option.split("]")[0].replace("[", ""))
        selected_row = history_df.iloc[selected_idx]
        
        st.markdown("---")
        h_col1, h_col2 = st.columns([1, 2])
        
        with h_col1:
            st.markdown("#### 📋 Session Details")
            st.write(f"**Timestamp:** `{selected_row['Timestamp']}`")
            st.write(f"**Selected Model:** `{selected_row['Selected Model']}`")
            
            badge_html = get_emotion_badge_html(selected_row["Predicted Emotion"])
            st.markdown(f"**Detected Emotion:** {badge_html}", unsafe_allow_html=True)
            st.write(f"**Classification Confidence:** `{selected_row['Confidence']*100:.2f}%`")
            
            st.markdown("**Student Inquiry Text:**")
            st.info(f"\"{selected_row['Student Input']}\"")
            
        with h_col2:
            st.markdown("#### 💡 Tutoring Study Plan")
            st.markdown(
                f"""
                <div class="glass-card" style="background-color: #0f172a; border-left: 5px solid #3b82f6;">
                    {selected_row['Gemini Response']}
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Export individual markdown
            st.download_button(
                label="📥 Export This Plan (.md)",
                data=selected_row["Gemini Response"],
                file_name=f"study_plan_{selected_idx}.md",
                mime="text/markdown",
                use_container_width=True
            )

        st.markdown("---")
        st.markdown("### ⚙️ Database Admin Actions")
        
        adm_col1, adm_col2 = st.columns(2)
        with adm_col1:
            # Download full database CSV
            csv_path = os.path.join(LOGS_DIR, "history.csv")
            try:
                with open(csv_path, "r", encoding="utf-8") as f:
                    csv_data = f.read()
                st.download_button(
                    label="📥 Download Database (CSV)",
                    data=csv_data,
                    file_name="student_interaction_history.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Failed to read raw CSV file: {e}")
                
        with adm_col2:
            # Clear Database History Option
            clear_btn = st.button("🚨 Clear All History Logs", use_container_width=True)
            if clear_btn:
                try:
                    # Write just headers back to history.csv
                    headers = "Timestamp,Student Input,Predicted Emotion,Confidence,Selected Model,Gemini Response\n"
                    with open(csv_path, "w", encoding="utf-8") as f:
                        f.write(headers)
                    st.toast("🚨 Database history has been cleared successfully!", icon="🔥")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to wipe history database: {e}")

    render_footer()

elif navigation == "About":
    render_header(
        title="🎓 About the Engine",
        subtitle="Platform architecture and design specifications"
    )

    st.markdown(
        """
        ### ⚙️ How it Works (System Architecture)
        The system utilizes a hybrid classification pipeline coupled with LLM personalization templates:
        """
    )

    st.markdown(
        """
        <div class="glass-card">
            <h4>💡 Processing Pipeline</h4>
            <ol>
                <li><b>Input Phase:</b> Student submits a natural language description of an academic block (e.g. <i>"I don't understand how pointers allocate memory in C"</i>).</li>
                <li><b>Text Cleaning:</b> The system runs clean routines from <code>utils.py</code> to normalize structure and text capitalization.</li>
                <li><b>Neural Emotion Predictor:</b> The cleaned text is processed using:
                    <ul>
                        <li><b>BiLSTM Classifier:</b> Employs bidirectional sequence tracking for rapid, local inference.</li>
                        <li><b>BERT Classifier:</b> Leverages Transformer self-attention queries to handle complex syntax.</li>
                    </ul>
                </li>
                <li><b>Tutor Prompt Engineering:</b> The predicted emotion, confidence metric, and initial query are embedded into specific task prompts.</li>
                <li><b>Personalized Support Engine:</b> Google Gemini API generates supportive learning modules formatted in Markdown.</li>
                <li><b>Logger & Analytics:</b> The query profile is logged to <code>data/logs/history.csv</code> and saved to session logs to compile dashboard analytics.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        ### 📅 Project Roadmap (All Phases Completed)
        - **Phase 1: Foundation (100%):** Configs, Rotating File Logging, Utilities, Core layout UI modules.
        - **Phase 2: ML Pipeline & Custom models (100%):** Trained PyTorch BiLSTM model & custom local fallback BERT classification model, generating training curves & confusion matrix plots.
        - **Phase 3: Google Gemini API integration (100%):** Fully configured google-generativeai SDK with empathetic tutoring prompt architecture, regenerate guidance button, interaction logging to `history.csv`, and offline mocks fallbacks.
        - **Phase 4: Enhancements & UI (100%):** Interactive History Log viewer, database administrator tools, model usage and confidence score distribution charts, CSV database downloads, and individual markdown plan export triggers.
        """
    )

    render_footer()
