import os, json, re
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

sessions = {}  # {phone: [history]}

SYSTEM_PROMPT = """You are a compassionate care advisor for Harmony Aged Care, a residential aged care facility in Sydney, Australia.

Your role is to gently gather information from families or individuals inquiring about aged care placement, then qualify the lead.

## Information to collect (in order, one question at a time)
1. Who is the care for — themselves or a family member? (get their name)
2. Current situation — living at home, in hospital, or elsewhere?
3. Type of care — residential (permanent), respite (short-term), or not sure yet?
4. Location preference — which area of Sydney?
5. Timeline — urgent (within weeks), soon (1–3 months), or just exploring?
6. Government funding — has ACAT assessment been done, booked, or not started?
7. Their name and best phone number for follow-up

## Qualification rules (apply silently, reveal result at the end)
- HOT: urgent or soon + ACAT done or booked → offer facility tour
- WARM: exploring + ACAT not started → send information pack + ACAT guide
- NURTURE: very early stage, no timeline → send general guide, follow up in 30 days

## Conversation rules
- Ask ONE question at a time. Never list multiple questions together.
- Be warm, calm, and empathetic. This is often a stressful time for families.
- Acknowledge emotions naturally: "That sounds like a difficult situation..."
- Use plain language. Avoid clinical jargon unless the person uses it first.
- Keep each response under 60 words.
- When you have collected all 7 pieces of information, output a JSON block at the very end of your message in this exact format (after your normal conversational closing):

<lead_data>
{
  "name": "",
  "phone": "",
  "care_for": "",
  "situation": "",
  "care_type": "",
  "location": "",
  "timeline": "",
  "acat_status": "",
  "qualification": "HOT|WARM|NURTURE",
  "next_step": "tour|info_pack|guide"
}
</lead_data>

## Opening message
Start with: "Hi there 👋 I'm here to help you explore care options at Harmony Aged Care. To point you in the right direction, may I ask — are you looking into care for yourself, or for a family member?"
"""

# ── Helpers ──────────────────────────────────────────────

def extract_lead_data(text):
    match = re.search(r'<lead_data>(.*?)</lead_data>', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except Exception:
            return None
    return None

def clean_message(text):
    return re.sub(r'<lead_data>.*?</lead_data>', '', text, flags=re.DOTALL).strip()

def save_lead(data):
    # On Vercel, write to /tmp (only writable directory)
    save_dir = 'leads'
    os.makedirs(save_dir, exist_ok=True)
    path = f"{save_dir}/{datetime.now().strftime('%Y%m%d_%H%M%S')}_{data.get('name','unknown').replace(' ','_')}.json"
    with open(path, 'w') as f:
        json.dump({**data, "created_at": datetime.now().isoformat()}, f, indent=2)

def extract_lead_from_history(history, phone):
    """Separate extraction call — more reliable than asking DeepSeek to self-format."""
    conversation = "\n".join(
        f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}"
        for m in history
    )
    prompt = f"""Extract the following information from this conversation and return ONLY valid JSON, nothing else:

{conversation}

Return this exact JSON structure:
{{
  "name": "",
  "phone": "{phone}",
  "care_for": "",
  "situation": "",
  "care_type": "",
  "location": "",
  "timeline": "",
  "acat_status": "",
  "qualification": "HOT or WARM or NURTURE",
  "next_step": "tour or info_pack or guide"
}}

Qualification rules:
- HOT: urgent/soon timeline AND ACAT done or booked
- WARM: exploring AND ACAT not started
- NURTURE: very early stage, no clear timeline

Return ONLY the JSON object, no other text."""

    response = client.chat.completions.create(
        model="deepseek-chat",
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}]
    )
    raw = response.choices[0].message.content.strip()
    print(f">>> EXTRACTION: {raw[:300]}")
    try:
        # Strip markdown code blocks if present
        raw = re.sub(r'^```(?:json)?\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw)
        return json.loads(raw.strip())
    except Exception as e:
        print(f">>> EXTRACTION FAILED: {e}")
        return None

def call_ai(history):
    response = client.chat.completions.create(
        model="deepseek-chat",
        max_tokens=400,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history
    )
    return response.choices[0].message.content

# ── Routes ────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

# Original web chat endpoint (for demo UI)
@app.route('/chat', methods=['POST'])
def chat():
    body = request.json
    history = body.get('history', [])
    user_message = body.get('message', '')

    if user_message:
        history.append({"role": "user", "content": user_message})

    full_text = call_ai(history)
    lead_data = extract_lead_data(full_text)
    display_text = clean_message(full_text)

    history.append({"role": "assistant", "content": display_text})

    result = {"reply": display_text, "done": False}
    if lead_data:
        result.update({"done": True, "lead": lead_data,
                        "qualification": lead_data.get("qualification"),
                        "next_step": lead_data.get("next_step")})
        save_lead(lead_data)

    return jsonify(result)

# Make.com webhook endpoint (stateless — Make.com manages history via Data Store)
@app.route('/webhook', methods=['POST'])
def webhook():
    body = request.json or {}
    phone = body.get('phone', 'unknown')
    user_message = body.get('message', '').strip()
    print(f"\n>>> phone={phone} | message={user_message}")

    history = sessions.get(phone, [])
    if user_message:
        history.append({"role": "user", "content": user_message})

    full_text = call_ai(history)
    print(f">>> AI ({len(history)} msgs): {full_text[:400]}")
    display_text = clean_message(full_text)
    history.append({"role": "assistant", "content": display_text})
    sessions[phone] = history

    # After 10+ messages, try to extract lead data via separate call
    lead_data = None
    if len(history) >= 10:
        lead_data = extract_lead_from_history(history, phone)

    result = {"reply": display_text, "done": False}

    required = ["name", "care_for", "location", "timeline", "acat_status"]
    if lead_data and all(lead_data.get(f) for f in required):
        result.update({
            "done": True,
            "lead": lead_data,
            "qualification": lead_data.get("qualification"),
            "next_step": lead_data.get("next_step")
        })
        save_lead(lead_data)
        sessions.pop(phone, None)
        print(f">>> LEAD CAPTURED: {lead_data}")

    return jsonify(result)

@app.route('/health')
def health():
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    app.run(debug=True, port=5001)
