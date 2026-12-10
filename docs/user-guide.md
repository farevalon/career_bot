# User guide

*For people who don't code.* Upload your CV and get a job market analysis, a view of where your field is heading,
and a personal development plan, based on the World Economic Forum *Future of Jobs Report 2025* and current job
postings. Then ask follow-up questions in a chat.

## What it does

| | |
|---|---|
| **Reads your CV** | Pulls out your role, years of experience, skills, industries and education. |
| **Checks the market** | Collects current postings from LinkedIn, StepStone and the Bundesagentur für Arbeit and compares them with your profile. |
| **Looks ahead** | Uses the WEF report to show which skills and roles are growing, with page references you can check. |
| **Plans your next steps** | A plan for the next 3 months, 6 months and 1–2 years, matched to your seniority. |

## Install (about 10 minutes, once)

You need a computer with Windows, macOS or Linux, an internet connection, and a small prepaid balance on
OpenRouter, the service that runs the AI models.

1. **Get an OpenRouter key.** Create an account at [openrouter.ai](https://openrouter.ai), add a few dollars of
   credit, and create a key at [openrouter.ai/keys](https://openrouter.ai/keys). It looks like `sk-or-v1-…`. Keep
   it private.
2. **Install uv**, a small tool that sets up everything else. Open a terminal (Windows: *PowerShell*; Mac:
   *Terminal*) and paste:

    ```text
    Windows:   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
    Mac/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

    Close and reopen the terminal afterwards.

3. **Download the app.** On the [GitHub page](https://github.com/farevalon/career_bot) click *Code → Download ZIP*,
   unzip it, and open a terminal in that folder.
4. **Add your key.** Copy the file `.env.example` to a new file named `.env`, open it in a text editor and paste
   your key after `OPENROUTER_API_KEY=`.
5. **Start the app:**

    ```text
    uv sync
    uv run streamlit run main.py
    ```

    Your browser opens the app at `http://localhost:8501`. Next time, only the last line is needed.

## Use it

1. **User information tab:** upload your CV (PDF, Word, or text, up to 5 MB) and click *Extract profile from CV*.
   Check the result, then choose your target role, location and career goal.
2. **Click *Generate assessment*** at the top. Choose *Concise* for short results or *Detailed* for full
   explanations. A progress box shows each step, and the badges at the top turn green as you finish each step. The
   first run also downloads the WEF report, which takes a few minutes.
3. **Read the tabs.** Each has a *Download* button that saves the text as a file.

    | Tab | What you get |
    |---|---|
    | Job market analysis | How many postings, top titles and employers, how your skills compare, WEF trends with page numbers, and a chart of how well you match each posting |
    | Strategic development | Where demand is going in 2–5 years, emerging roles, and two or three paths you could take |
    | Personal development | A step-by-step plan |

4. **Career chat:** ask anything about your career, or click one of the suggested starter questions. Under each
   answer, *Tools used* shows where the information came from. Click a suggested question to continue.
5. **Save your work:** *Save session* in the left sidebar creates a PDF report and a file you can load again later
   under *Settings → Session*.

## Chat tips

| Ask | The bot will |
|---|---|
| Which skills will matter most for my role by 2030? | Search the WEF report and cite pages |
| Show me current openings for data engineers in Munich. | Search job sites live and link the postings |
| Which StepStone postings mention MLOps? | Search the postings already collected |
| What am I missing for a Head of Data Science role? | Compare your CV skills with the role |
| Do I fit Lead Data Scientist roles, and what should I prepare? | Compare your background with about 100 real Senior Data Scientist, Lead Data Scientist and Senior Research Scientist job descriptions, name strengths and gaps, and recommend whether and how to apply |

To use the job descriptions, open *Settings → Knowledge base* once and click *Download and index job
descriptions*. It takes a few minutes and costs well under one cent.

!!! note
    The bot answers career, skills and job-market questions only. It gives general information on contracts or
    visas and recommends a professional for those.

## Privacy and cost

- The app runs on your computer. Your CV text is sent to the AI model through OpenRouter to be analysed; nothing
  is published.
- Saved sessions stay in the `sessions` folder on your computer. Your key is never saved in them.
- The left sidebar shows what you have spent. A full assessment usually costs a few cents, depending on the model
  chosen in *Settings*.

## Questions

**The app says OPENROUTER_API_KEY is missing.**
: Check that the file is named exactly `.env` (not `.env.txt`), that the key is on the
  `OPENROUTER_API_KEY=` line, then restart the app.

**A job site shows a warning.**
: Job sites sometimes block automated searches or change their pages. The other sources still work; try again
  later.

**My CV could not be read.**
: Scanned PDFs are images without text. Export your CV as a normal PDF or Word file and upload it again.

**Can I get the answers in German, Spanish or another language?**
: Yes: *Settings → Answer language*. Pick a language or type another one. In the chat you can also simply write in
  your language; the bot answers in it.

**Can I use another AI model?**
: Yes: *Settings → Model* lets you pick models from OpenAI or Anthropic.
