# 🧠 Serenity — Mental Health Awareness & Education Agent

> An AI-powered mental wellness companion built with **IBM Watsonx.ai (Granite-3-8b-Instruct)** and **Streamlit**.

---

## ✨ Features

| Feature | Description |
|---|---|
| **💬 AI Chat** | Conversational interface powered by IBM Granite — empathetic, safe-messaging compliant |
| **📊 Wellness Dashboard** | Mood trend charts, stress history, wellness wheel radar, mood distribution pie chart |
| **📋 Stress Assessment** | 10-question psychoeducational stress screening with scored feedback |
| **🌿 Self-Care Planner** | Create, categorise, track, and complete personalised self-care tasks |
| **👨‍👩‍👧 Family Support** | Wellness profiles for family members with mood tracking and support notes |
| **📚 Awareness Library** | Curated mental health education cards, warning signs, and coping strategies |
| **🔥 Wellness Streak** | Daily check-in streak tracker in the sidebar |

---

## 🚀 Quick Start

### 1. Clone / navigate to project folder
```bash
cd mental-health-agent
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure IBM credentials
Edit the `.env` file:
```env
IBM_API_KEY=your_actual_ibm_api_key
IBM_PROJECT_ID=your_actual_project_id
IBM_WATSONX_URL=https://us-south.ml.cloud.ibm.com
```

> **Get credentials:** [IBM Cloud Console](https://cloud.ibm.com) → Watsonx.ai → Project → Manage → API Keys

### 4. Run the app
```bash
streamlit run app.py
```

---

## 🔧 Customising the Agent — `AGENT_INSTRUCTIONS`

All agent behaviour is controlled through the `AGENT_INSTRUCTIONS` dictionary at the top of [`app.py`](app.py):

```python
AGENT_INSTRUCTIONS = {
    "agent_name": "Serenity",           # Change the agent's name
    "empathy_level": "high",            # "low" | "medium" | "high" | "ultra"
    "communication_style": "warm_professional",  # "clinical" | "warm_professional" | "casual_friendly"
    "safe_messaging_guidelines": True,  # Toggle safe-messaging for crisis content
    "crisis_detection": True,           # Auto-detect crisis keywords
    "specializations": [...],           # Add/remove wellness focus areas
    "awareness_topics": {...},          # Customise the library content
    "stress_scale_questions": [...],    # Edit assessment questions
    "self_care_categories": [...],      # Define task categories
    "crisis_resources": {...},          # Update helpline numbers by region
}
```

---

## 🔒 Security

- IBM API key is loaded from `.env` — never hard-coded
- `.env` is excluded from version control (via `.gitignore`)
- All communication goes through IBM's secure Watsonx.ai REST API

---

## 🏗️ Project Structure

```
mental-health-agent/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .env                # IBM credentials (not committed)
├── .env.example        # Template for credentials
└── README.md           # This file
```

---

## ⚕️ Disclaimer

Serenity is an **AI wellness educator** — it is not a licensed therapist, psychologist, or medical professional.
It does **not** diagnose or treat mental health conditions.
Always consult a qualified mental health professional for clinical guidance.

---

*Built with 💙 using IBM Watsonx.ai · Granite-3-8b-Instruct · Streamlit*
