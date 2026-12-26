"""Six conversation flows against the live model. Transcripts go to transcripts/."""
from pathlib import Path
from matching_agent import Chat
START = "Find me candidates with React and 3+ years experience"
FLOWS = {
 "1_search": [START],
 "2_compare": [START, "Compare the top 3 matches side by side"],
 "3_why": [START, "Why did John rank higher than Jane?"],
 "4_refine": [START, "Make TypeScript a must-have and require 5+ years", "What changed and why?"],
 "5_interview": [START, "Generate interview questions for the top candidate"],
 "6_new_role": [START, "New role: Python backend engineer with AWS, 2+ years", "quit"],
}
Path("transcripts").mkdir(exist_ok=True)
for name, turns in FLOWS.items():
    chat, log = Chat(), []
    for t in turns:
        out = chat.send(t)
        assert t == "quit" or out, f"{name}: no reply"
        log.append(f"## You: {t}\n\n{out or '(session ended)'}\n")
    Path(f"transcripts/{name}.md").write_text("\n".join(log), encoding="utf-8")
    print("DONE", name)
