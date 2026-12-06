# Screen-recording script (target 8 minutes)

Before you press record: `ollama list` shows `qwen2.5:3b`; delete `outputs/relay.db`; open the app (`uv run streamlit run app.py`); close other heavy apps (8 GB RAM).
A day can take a few minutes on a laptop CPU. It is fine to pause the recording while a day runs; say so in the narration.

| Time | Show | Say |
|---|---|---|
| 0:00 | Terminal: `ollama list` and `ollama ps` | "This runs on my laptop. The model is qwen2.5:3b, 4-bit, served by Ollama. No cloud is used." |
| 0:30 | The `data` folder: the brief, a SkillCraft sheet, a BizTalk sheet, a coordinator note | "This is the messy input: an email, vendor sheets in different formats, and notes. Two trainees are both called Riya." |
| 1:30 | App, Plan tab: **Draft the plan** | "The model reads the email. Code picks the vendors and checks seats, dates, certification and payer rules. Here is why CodeNest was rejected for Computer." |
| 2:15 | Approve the plan (human step 1) | "A person approves before anything goes live." |
| 2:30 | **Run day 1**, then the Trace tab | "Every agent step is logged: agent, input, output, time, did its checks pass. Nikhil is missing from SkillCraft's sheet, so it becomes a review item. Nothing is invented." |
| 3:30 | **Run day 2**, then Needs you | "Lakshmi is on the sheet twice with different answers. Code will not pick one." |
| 4:15 | **Run day 3**, then Needs you | "'Riya dropped?' is hearsay and fits two Riyas: not a drop. 'Rahul may skip' is only a flag. The client's email adds Logic: the plan becomes version 2." |
| 5:15 | Plan tab: plan v2 and its failed check | "Trainees can't pay for Logic: only 6 of 20 agreed in writing. v1 keeps running." |
| 5:45 | **FAILURE CAUGHT.** Option A: in the Trace tab open a step whose notes show a rejected model answer and its retry (run `uv run python scripts/evaluate.py` beforehand if none showed up). Option B: stop the app, set `LLM_PROVIDER=off` in `.env`, start it, delete the db, **Draft the plan** | A: "The model quoted a sentence that isn't in the message. Code rejected it and retried with the reason." B: "With the model off, the system says so, nothing is guessed, and the work goes to the human queue." |
| 6:45 | Run days 4 and 5 (after switching back to `ollama` if you used B) | "The resent file is recognised and ignored. Riya's own email proposes her drop; Sourav's silence proposes another. Code only proposes." |
| 7:30 | Messages tab: approve one message (human step 2), Needs you: confirm a drop | "Nothing leaves without approval." |
| 8:00 | Status tab | "Trainees per stage, who is stuck and why, and cost by payer, with 'not decided' on its own line." |
| 8:30 | Terminal: `uv run python scripts/evaluate.py`, then open `outputs/evaluation.md` | "Eighteen cases, checked against the stored result. The score is X of 18. Here is what the small model got wrong." |
| 9:15 | Close | "What works, what fails, and what I would do next is in my honesty page." |