"""
medical_chatbot_complex.py
Advanced single-file student medical chatbot with more complex logic.

Features:
- Lightweight symptom parsing (keywords + fuzzy matching)
- Severity scoring using weighted symptoms
- Rule-based triage engine (self-care / doctor / emergency)
- Follow-up question engine when critical info is missing
- Session context memory (within one run)
- Simple logging to `chat_log.txt`
- Student-friendly comments and structure

NOT a real medical tool. Always advise emergency services for red flags.
"""

import re
import time
import json
from difflib import get_close_matches
from datetime import datetime

# ---------------------------
# Configuration & Knowledge
# ---------------------------

# A compact knowledge base with symptoms, weights, and text snippets.
# Weights are used in scoring: higher = more severe / more concerning.
SYMPTOM_LIBRARY = {
    # symptom_keyword: {aliases, weight, brief_explanation}
    "fever": {
        "aliases": ["fever", "temperature", "hot", "febrile"],
        "weight": 3,
        "explain": "Elevated body temperature (fever) often indicates infection."
    },
    "high_fever": {
        "aliases": ["high fever", "103", "39.4", "40", "104"],
        "weight": 5,
        "explain": "Very high fever increases risk and may need urgent care."
    },
    "cough": {
        "aliases": ["cough", "coughing", "hack"],
        "weight": 2,
        "explain": "Cough clears airways; persistent or blood-tinged cough is concerning."
    },
    "blood": {
        "aliases": ["blood", "bleeding", "bleed"],
        "weight": 5,
        "explain": "Any uncontrolled bleeding is a medical emergency."
    },
    "chest_pain": {
        "aliases": ["chest pain", "pressure in chest", "chest tightness"],
        "weight": 6,
        "explain": "Chest pain can indicate heart or lung problems — treat as an emergency if severe."
    },
    "difficulty_breathing": {
        "aliases": ["shortness of breath", "difficulty breathing", "can't breathe", "breathless", "wheeze"],
        "weight": 6,
        "explain": "Difficulty breathing is an emergency when severe."
    },
    "vomiting": {
        "aliases": ["vomit", "vomiting", "throwing up"],
        "weight": 3,
        "explain": "Repeated vomiting can cause dehydration and needs evaluation."
    },
    "diarrhea": {
        "aliases": ["diarrhea", "runny stool", "loose stool"],
        "weight": 3,
        "explain": "Severe or bloody diarrhea causes dehydration and may need medical care."
    },
    "dizziness": {
        "aliases": ["dizzy", "dizziness", "lightheaded"],
        "weight": 3,
        "explain": "Dizziness can be benign or a sign of low blood pressure/dehydration."
    },
    "loss_of_consciousness": {
        "aliases": ["unconscious", "passed out", "blackout", "faint"],
        "weight": 6,
        "explain": "Loss of consciousness is an emergency."
    },
    "rash": {
        "aliases": ["rash", "hives", "skin rash", "red spots"],
        "weight": 2,
        "explain": "Rash may be allergic or infectious; rapid spread or fever is concerning."
    },
    "severe_headache": {
        "aliases": ["worst headache", "severe headache", "sudden headache"],
        "weight": 5,
        "explain": "Sudden, severe headaches can be a sign of serious problems."
    },
    "abdominal_pain": {
        "aliases": ["stomach pain", "abdominal pain", "belly pain"],
        "weight": 3,
        "explain": "Severe localized pain or pain with fever may need urgent review."
    }
}

# Follow-up questions for missing critical info.
FOLLOW_UP_QUESTIONS = {
    "fever_temp": "Do you know the exact temperature (°C or °F)? If yes, please type it (e.g., 38.5°C or 101°F).",
    "duration": "How long have you had these symptoms? (hours/days)",
    "bleeding": "Is the bleeding controlled (yes/no)?",
    "breathing": "Are you able to speak in full sentences, or is it very hard to breathe? (type: 'ok' or 'hard')",
    "consciousness": "Is the person fully awake and responsive? (yes/no)"
}

# Red-flag keywords that force emergency response immediately
RED_FLAG_KEYWORDS = {"chest_pain", "difficulty_breathing", "blood", "loss_of_consciousness", "severe_headache", "high_fever"}

# ---------------------------
# Utilities
# ---------------------------

def log_interaction(entry: dict):
    """Append conversation event to a local JSON-lines log file."""
    entry['timestamp'] = datetime.utcnow().isoformat() + "Z"
    with open("chat_log.txt", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def normalize_text(text: str) -> str:
    """Lowercase and remove extra characters for basic NLP."""
    text = text.lower()
    text = re.sub(r"[^\w\s\.\-°]", " ", text)  # keep numbers, words, dots, degree symbol
    return re.sub(r"\s+", " ", text).strip()

def fuzzy_match_keyword(word: str, choices: list, cutoff: float = 0.8):
    """Return best fuzzy match using difflib, or None."""
    matches = get_close_matches(word, choices, n=1, cutoff=cutoff)
    return matches[0] if matches else None

# ---------------------------
# Symptom Parser (complex logic)
# ---------------------------

class SymptomParser:
    """
    Extracts symptom keys from free text using:
    - direct keyword matching,
    - alias lists from SYMPTOM_LIBRARY,
    - fuzzy matching for misspellings,
    - numeric extraction for temperatures.
    """

    def __init__(self, symptom_lib):
        self.symptom_lib = symptom_lib
        # Build a reverse map of alias -> canonical symptom key
        self.alias_map = {}
        for key, info in symptom_lib.items():
            for a in info["aliases"]:
                self.alias_map[a] = key

    def parse(self, text: str):
        text_norm = normalize_text(text)
        tokens = text_norm.split()
        found = set()
        # 1) direct alias scanning (multi-word included)
        for alias, key in self.alias_map.items():
            if alias in text_norm:
                found.add(key)

        # 2) token-level fuzzy check for short typos
        if not found:
            for token in tokens:
                match = fuzzy_match_keyword(token, list(self.alias_map.keys()), cutoff=0.85)
                if match:
                    found.add(self.alias_map[match])

        # 3) numeric temperature detection
        temp = self.extract_temperature(text_norm)
        if temp is not None:
            # interpret numeric temp thresholds (assuming user might say "101F" or "38C")
            if temp >= 39.4 or temp >= 103.0:  # high fever in C or F thresholds; check both heuristics
                found.add("high_fever")
            else:
                found.add("fever")

        return list(found)

    @staticmethod
    def extract_temperature(text: str):
        """
        Try to find patterns like 38C, 38.5°C, 101F, 101°F, or '39 degrees'.
        Returns numeric temperature normalized to degrees (no unit conversion done automatically).
        For complex conversions user followup will be used.
        """
        # Patterns: number followed by C or F
        m = re.search(r"(\d{2}(?:\.\d)?)\s*°?\s*(c|f)\b", text)
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            # Normalize: return Fahrenheit as-is; we treat threshold heuristically later
            if unit == 'c':
                return val  # Celsius
            else:
                return val  # Fahrenheit
        # Pattern: 'temperature 101' or 'temp 38'
        m2 = re.search(r"(?:temp|temperature)\s*(\d{2}(?:\.\d)?)", text)
        if m2:
            return float(m2.group(1))
        # Pattern: '(\d{2}) degrees'
        m3 = re.search(r"(\d{2}(?:\.\d)?)\s*degrees", text)
        if m3:
            return float(m3.group(1))
        return None

# ---------------------------
# Triage Engine (decision logic)
# ---------------------------

class TriageEngine:
    """
    Assigns a score to detected symptoms, applies rule overrides for red flags,
    and provides recommended action with explanation and confidence.
    """

    def __init__(self, symptom_lib, red_flags):
        self.symptom_lib = symptom_lib
        self.red_flags = red_flags

    def compute_score(self, detected_symptoms):
        """
        Score = sum of weights from the symptom library.
        Additional heuristics:
         - If both fever and cough present => +1
         - If vomiting/diarrhea present together => +1
        """
        score = 0
        reasons = []
        for s in detected_symptoms:
            w = self.symptom_lib.get(s, {}).get("weight", 0)
            score += w
            reasons.append(f"{s} (w={w})")
        # heuristic pairs
        if "fever" in detected_symptoms and "cough" in detected_symptoms:
            score += 1
            reasons.append("fever+cough (heuristic +1)")
        if "vomiting" in detected_symptoms and "diarrhea" in detected_symptoms:
            score += 1
            reasons.append("vomiting+diarrhea (dehydration risk +1)")
        return score, reasons

    def triage(self, detected_symptoms, context):
        """
        Produce triage outcome: 'self-care', 'see-doctor', or 'emergency'
        Also compute a confidence score and short explanation.
        """
        # immediate red-flag check
        for rf in self.red_flags:
            if rf in detected_symptoms:
                return {
                    "action": "emergency",
                    "confidence": 0.99,
                    "explain": f"Red-flag symptom detected: {rf}. Immediate medical attention advised."
                }

        # compute score
        score, reasons = self.compute_score(detected_symptoms)

        # by using duration and bleeding breathing method this allows the bot to adjust the context . 

       
        duration_hours = None
        if context.get("duration"):
            try:
                
                d = context["duration"].lower()
                m_days = re.search(r"(\d+)\s*day", d)
                m_hours = re.search(r"(\d+)\s*hour", d)
                m_num = re.search(r"(\d+)", d)
                if m_days:
                    duration_hours = int(m_days.group(1)) * 24
                elif m_hours:
                    duration_hours = int(m_hours.group(1))
                elif m_num:
                    duration_hours = int(m_num.group(1))
            except Exception:
                duration_hours = None

        # duration heuristic
        if duration_hours is not None and duration_hours >= 72:
            score += 2
            reasons.append("long duration (>=72h) +2")

        # bleeding heuristic
        if context.get("bleeding") == "no":
            pass
        elif context.get("bleeding") == "yes":
            score += 4
            reasons.append("active bleeding reported (+4)")

        # breathing heuristic
        if context.get("breathing") == "hard":
            score += 6
            reasons.append("severe breathing difficulty reported (+6)")

        # map score to action thresholds (tunable)
        if score >= 9:
            action = "emergency"
            confidence = min(0.95, 0.5 + score * 0.05)
        elif 5 <= score < 9:
            action = "see-doctor"
            confidence = min(0.9, 0.3 + score * 0.08)
        else:
            action = "self-care"
            confidence = max(0.4, 0.6 - score * 0.05)

        explain = f"Score={score}. Reasons: {', '.join(reasons)}"
        return {
            "action": action,
            "confidence": round(confidence, 2),
            "explain": explain
        }

# ---------------------------
# Conversation Manager
# ---------------------------

class ConversationSession:
    """
    Represents a single chat session. Stores detected symptoms, context,
    and handles follow-ups until triage can be performed with required info.
    """

    def __init__(self, parser, triage_engine):
        self.parser = parser
        self.triage = triage_engine
        self.detected = []
        self.context = {}  # duration, temp, bleeding, breathing, consciousness
        self.history = []  # store exchanges
        self.asked_follow_ups = set()

    def ingest_user_input(self, text):
        self.history.append({"from": "user", "text": text})
        # parse input for symptoms
        found = self.parser.parse(text)
        for f in found:
            if f not in self.detected:
                self.detected.append(f)
        # also check for direct answers to followups (yes/no, numbers)
        self._absorb_followup_answer(text)
        log_interaction({"event": "user_input", "text": text, "detected": found})

    def _absorb_followup_answer(self, text):
        t = text.lower().strip()
        # temperature
        temp = self.parser.extract_temperature(t)
        if temp is not None:
            self.context["temp_raw"] = t
            self.context["temp_number"] = temp
        # yes/no style answers for bleeding, breathing, consciousness
        if re.search(r"\b(bleed|bleeding|blood)\b", t):
            if re.search(r"\b(no|not|none|stopped)\b", t):
                self.context["bleeding"] = "no"
            elif re.search(r"\b(yes|y|still|continuous|ongoing)\b", t):
                self.context["bleeding"] = "yes"
        if re.search(r"\b(hard|difficult|cant breathe|can't breathe|cannot breathe|very hard)\b", t):
            self.context["breathing"] = "hard"
        if re.search(r"\b(ok|fine|yes|can talk|i can)\b", t) and "breathing" not in self.context:
            # ambiguous but helpful
            self.context["breathing"] = "ok"
        if re.search(r"\b(unconscious|faint|passed out|not responding)\b", t):
            self.context["consciousness"] = "no"
        if re.search(r"\b(awake|responsive|alert|yes)\b", t) and "consciousness" not in self.context:
            self.context["consciousness"] = "yes"
        # duration like '2 days' or '48 hours'
        m = re.search(r"(\d+)\s*(day|days|hour|hours|hr|hrs)", t)
        if m:
            self.context["duration"] = m.group(0)

    def need_followups(self):
        """
        Decide which follow-ups are required:
         - If fever present and no temperature recorded -> ask temp
         - If bleeding symptom detected but no bleeding answer -> ask bleeding
         - If breathing-related symptom detected but breathing not recorded -> ask breathing
         - If loss_of_consciousness suspected but consciousness not recorded -> ask consciousness
         - If no symptoms detected -> ask clarifying question
        """
        # priority followups
        needed = []
        if any(s in self.detected for s in ("fever", "high_fever")) and "temp_number" not in self.context:
            needed.append(("fever_temp", FOLLOW_UP_QUESTIONS["fever_temp"]))
        if "blood" in self.detected and "bleeding" not in self.context:
            needed.append(("bleeding", FOLLOW_UP_QUESTIONS["bleeding"]))
        if any(s in self.detected for s in ("difficulty_breathing",)) and "breathing" not in self.context:
            needed.append(("breathing", FOLLOW_UP_QUESTIONS["breathing"]))
        if "loss_of_consciousness" in self.detected and "consciousness" not in self.context:
            needed.append(("consciousness", FOLLOW_UP_QUESTIONS["consciousness"]))
        # general: if no symptom found, ask user to describe more
        if not self.detected:
            needed.append(("clarify", "Please describe your main problem or symptom in one sentence (e.g., 'I have fever and cough for 2 days')."))
        return needed

    def conclude_triage(self):
        """Run triage and return result object."""
        result = self.triage.triage(self.detected, self.context)
        # create a human-friendly message
        explain_lines = []
        for s in self.detected:
            snippet = self.parser.symptom_lib.get(s, {}).get("explain", "")
            explain_lines.append(f"- {s}: {snippet}")
        if not explain_lines:
            explain_lines = ["No recognized symptom detected from input."]
        message = (
            "Triage result: {action}\nConfidence: {confidence}\n\nReasons: {explain}\n\n"
            "Detected issues:\n{detected}\n\nAdvice summary:\n{advice}"
        ).format(
            action=result["action"].upper(),
            confidence=result["confidence"],
            explain=result["explain"],
            detected="\n".join(explain_lines),
            advice=self._advice_for_action(result["action"])
        )
        log_interaction({"event": "triage", "detected": self.detected, "context": self.context, "result": result})
        return {"result": result, "message": message}

    @staticmethod
    def _advice_for_action(action):
        if action == "emergency":
            return ("This looks like an emergency. Call your local emergency number or go to the nearest emergency department immediately. "
                    "Do not wait. If someone is unconscious or there is severe bleeding, prioritize calling emergency services.")
        elif action == "see-doctor":
            return ("Please contact a healthcare provider promptly for evaluation — book an appointment or visit a clinic. "
                    "If symptoms worsen (higher fever, breathing difficulty, severe pain), seek emergency care.")
        else:
            return ("This appears suitable for self-care at home: rest, hydration, simple OTC medicines if appropriate. "
                    "Monitor symptoms and see a doctor if they get worse or last more than a few days.")

# ---------------------------
# Main Chat Loop (interactive)
# ---------------------------

def run_chatbot():
    parser = SymptomParser(SYMPTOM_LIBRARY)
    triage_engine = TriageEngine(SYMPTOM_LIBRARY, RED_FLAG_KEYWORDS)
    session = ConversationSession(parser, triage_engine)

    print("==== HSAP Advanced (Student Project) ====")
    print("Note: This is a demo chatbot for learning. It is NOT a doctor.")
    print("Type 'exit' to end. Describe your symptoms briefly (e.g., 'I have fever and cough for 2 days').")
    print("-----------------------------------------------------------------\n")

    while True:
        user_text = input("You: ").strip()
        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit"):
            print("Chatbot: Thank you. If this was urgent please contact local emergency services.")
            break

        # ingest and process
        session.ingest_user_input(user_text)

        # ask any needed follow-ups in order of priority
        followups = session.need_followups()
        if followups:
            # ask the first followup and loop for a user reply
            key, question = followups[0]
            session.asked_follow_ups.add(key)
            print("\nChatbot (follow-up):", question)
            # accept next user input synchronously here
            follow_response = input("You: ").strip()
            session.ingest_user_input(follow_response)
            # after answering the followup, re-evaluate loop (triage may still need other followups)
            continue

        # if no followups required, perform triage
        triage_out = session.conclude_triage()
        print("\nChatbot: " + ("="*40))
        print(triage_out["message"])
        print("="*40 + "\n")

        # After triage, ask if user needs more info or to continue
        resp = input("Chatbot: Do you want more detail about any detected issue? (type symptom name or 'no')\nYou: ").strip().lower()
        if resp in ("no", "n"):
            print("Chatbot: Alright. Take care and seek help if symptoms change.")
            # Optionally log session end
            log_interaction({"event": "session_end", "detected": session.detected, "context": session.context})
            # Reset session for a new conversation if desired
            session = ConversationSession(parser, triage_engine)
            print("\n--- You can start a new query now ---\n")
            continue
        else:
            # if user asks for more detail about a detected symptom, show snippet
            if resp in session.detected:
                snippet = parser.symptom_lib.get(resp, {}).get("explain", "No details available.")
                print(f"\nChatbot: Details for {resp}:\n{snippet}\n")
            else:
                # try fuzzy match to known symptoms
                all_keys = list(SYMPTOM_LIBRARY.keys())
                match = fuzzy_match_keyword(resp, all_keys, cutoff=0.6)
                if match:
                    print(f"\nChatbot: I think you meant '{match}'. Here's info:\n{parser.symptom_lib.get(match, {}).get('explain','')}\n")
                else:
                    print("\nChatbot: I don't have extra details on that. Try asking about a symptom like 'fever' or 'cough'.\n")

# ---------------------------
# Run script
# ---------------------------

if __name__ == "__main__":
    try:
        run_chatbot()
    except KeyboardInterrupt:
        print("\nChatbot: Session ended. Stay safe.")
