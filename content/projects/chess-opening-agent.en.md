---
slug: chess-opening-agent
lang: en
title: AI chess opening coach
short_title: "Chess opening coach"
domain: llm-rag-agents
order: 1
status: done
context: A chess federation
one_liner: "An agent that helps young players study their openings: for the position on the board, it gathers the masters' moves, an engine's verdict, an article and videos, then explains it all in plain English."
summary: "A LangGraph agent that combines five sources for each chess position: the Lichess database of master games, the Stockfish engine once the game leaves known theory, Wikichess articles found by vector search, YouTube videos, and a language model that writes the explanation. Lichess and Stockfish choose the moves; the language model explains them from that data only. The whole application, Angular interface included, starts with a single docker compose."
demo:
  kind: api
  cta: "Play an opening with the coach"
  what_you_see:
    - "A real board: every position you play is analyzed live by the agent, whose five steps light up one by one"
    - "The masters' moves and their results, Stockfish out of theory, the Wikichess excerpt, videos, then the coach's view and the model that wrote it"
    - "\"The agent replies\" mode: it answers with the masters' move, or Stockfish's out of theory"
metrics:
  - value: "10 of 10"
    label: "Right article retrieved"
    plain: "For each of the 10 openings in the database, vector search finds the right Wikichess article from the opening name Lichess returns. For an opening that is not in the database, the agent says so instead of quoting a nearby article."
    source: "sources/chess-opening-agent/depot/Hostin_Gregory_5_Presentation_102026.pptx (slide 7, measured on 2026-10-12) ; sources/chess-opening-agent/backend/app/agent.py (context_node)"
  - value: "0.24 s"
    label: "Explanation already written"
    plain: "A position that was already explained is read back from MongoDB in 0.24 s, against 28.4 s measured for its first write-up by Gemini, and no longer uses the model's free quota."
    source: "sources/chess-opening-agent/depot/Hostin_Gregory_5_Presentation_102026.pptx (slide 8, measured on 2026-10-26)"
  - value: "1 call"
    label: "For 8 moves played in a row"
    plain: "The interface waits 300 ms and cancels outdated analyses: a player who plays 8 moves in a row triggers a single call to the agent, for the last position."
    source: "sources/chess-opening-agent/depot/Hostin_Gregory_5_Presentation_102026.pptx (slide 10, Playwright test of 2026-10-19)"
  - value: "33 s"
    label: "Restart of the 8 services"
    plain: "After a full stop, docker compose brings the 8 services back in 33 s with their data intact: 17 video searches, 11 explanations and the 13 article chunks. A fresh install takes 6 min 29 s, image builds included."
    source: "sources/chess-opening-agent/README.md (Démarrage and Données gardées sections, checked on 2026-10-26) ; pptx slide 12"
stack: [Python, LangGraph, LangChain, Gemini, Milvus, Sentence Transformers, MongoDB, Stockfish, FastAPI, Angular, TypeScript, Docker, Pytest, uv]
skills: [agents, llm-apis, rag, vector-search, langchain, data-ingestion, fastapi, docker, testing, python, uv]
links:
  github: https://github.com/G-Hostin/chess-opening-agent
  notebooks: []
updated: 2026-11-27
---

## The problem

Case study: a chess federation wants to help its young players work on their openings. The data already exists, but it is scattered: master games on Lichess, an analysis engine such as Stockfish, Wikichess articles, YouTube videos. The task is an agent that brings them together for the position on the board, and a language model that explains it all in simple French without making anything up: no move, no number, no variation name that does not come from the data.

The brief set the stack (LangGraph, FastAPI, Milvus, MongoDB, Angular) and asked for a prototype delivered locally with docker compose. A second part asked for a study, without building it, of a system that finds a given position inside videos.

## What the demo does

You play moves on the board, or pick one of six prepared positions. For each position, the interface sends the FEN (the line of text that describes the position) to the agent and shows, next to the board:

- the opening name and the moves masters played in this position, with the number of games and the share of white wins, draws and black wins;
- Stockfish's evaluation and best move, once the position has left known theory;
- the coach's view, written by a language model (Gemini, or Mistral as a fallback) from that data only, with the Wikichess excerpt it used;
- up to three videos about the opening, French ones first.

Hovering over a master move draws it as an arrow on the board, and a click plays it. The "Recommended move" button follows theory, and the board flips so you can study an opening with Black.

On this site, the agent runs live on my server: every position you play goes through the same LangGraph graph, and its steps light up as they finish. "The agent replies" mode plays the recommended move back. A position already explained is read from the cache; beyond 15 new explanations a day per visitor, the analysis shows without the explanation. The coach writes in the page's language.

If the server does not answer, the demo shows the analyses of the six prepared positions, recorded on December 4, 2026 with the same API, including the failed Scholar's Mate: no master has played the position, and Stockfish finds mate in one.

The same agent is also an MCP server (Model Context Protocol, the standard that connects an AI assistant to tools), online at https://api.gregoryhostin.com/chess/mcp: Claude, ChatGPT, Claude Code or any other compatible MCP client can call its six read-only tools (playing moves, masters' moves, Stockfish, Wikichess excerpts, videos, full analysis), read its three resources and run its practice prompt, with the same caches and limits as the demo. The project page shows a session recorded against this server and a mini-inspector that calls it from the browser.

## Results

On the Italian Game (1.e4 e5 2.Nf3 Nc6 3.Bc4), Lichess recognizes the opening (ECO code C50): 51,257 master games went through this position (Lichess masters database, December 4, 2026). The coach quotes the most played moves with their real numbers (Bc5 in 26,897 games, Nf6 in 22,421) and uses the Wikichess excerpt about the Giuoco Piano and the Two Knights Defense. The position is in theory, so Stockfish is not called.

On the failed Scholar's Mate (1.e4 e5 2.Bc4 Nc6 3.Qh5 Nf6), no master has played the position. The agent switches to Stockfish, which finds mate in one with Qxf7#, and the coach says so without inventing an excerpt or a video.

Measured during the project:

- Vector search: with the opening name from Lichess, the right article comes back for all 10 openings in the database (similarity from 0.43 to 0.69).
- Memory: an explanation that was already written comes back in 0.24 s instead of 28.4 s; the videos of an opening already searched, in 0.03 s instead of 0.5 to 0.7 s.
- Interface: 8 moves in a row, one call to the agent.
- Delivery: fresh install in 6 min 29 s (4 min 36 s of builds, 1 min 53 s of start-up), restart in 33 s with all data found again.
- Tests: 4 Pytest tests pass in 18 s with no API key and no Docker, with Lichess, Stockfish, Milvus, YouTube and Gemini mocked. I checked that they fail if the switch to Stockfish is reversed.

What I spotted and fixed:

- For an opening missing from the database, Milvus still returned the closest article, with a score as high as a correct answer (the Nimzo-Indian brought back the King's Indian at 0.511). A threshold could not separate these cases, so the agent filters excerpts on the opening name, and the coach says it has no excerpt instead of relying on a nearby article.
- In the first tests, the model added variation names from its own memory. I tightened the prompt: only the data it receives, moves written exactly as in the data, 120 words at most. It stuck to it on the positions tested.
- Gemini's free tier allows 20 explanations a day: explanations are stored in MongoDB, and if Gemini refuses, the analysis still shows, with a button to ask for the explanation again.

## How it's built

```mermaid
flowchart LR
    U["Angular interface<br/>chessboard"] -->|"FEN"| A["FastAPI<br/>/api/v1/analyze"]
    subgraph Agent["LangGraph agent"]
        L["Lichess<br/>master moves"] -->|"known position"| C["Milvus<br/>Wikichess excerpts"]
        L -->|"out of theory"| S["Stockfish<br/>evaluation"] --> C
        C --> V["YouTube<br/>3 videos"] --> G["Gemini<br/>explanation"]
    end
    A --> L
    G --> R["Moves, evaluation, excerpt,<br/>videos and explanation"]
    M[("MongoDB<br/>videos and explanations")] -.-> V
    M -.-> G
```

- Agent: a five-step LangGraph graph. Lichess first; if no master has played the position, Stockfish (depth 15); then the article search, the videos and the explanation. The switch is a rule (does Lichess know the position?), not a decision of the language model: Lichess and Stockfish choose the moves, Gemini explains them.
- RAG: 10 Wikichess articles split into 13 chunks of 1,000 characters, embedded with Qwen3-Embedding-0.6B (1,024 dimensions, computed on CPU) and stored in Milvus. The search starts from the opening name Lichess returns, and only chunks of that opening are kept (metadata filter).
- Explanation: Gemini Flash at temperature 0.2, 300 tokens at most, with thinking turned off so the answer is not cut short. The prompt gives the position, the moves with their numbers, the evaluation and the excerpts, and forbids anything that is not in that data.
- Videos: one YouTube search per opening, embeddable videos of 4 to 20 minutes, strict filter for a young audience, at least 5,000 views, French first, 3 kept.
- MongoDB keeps videos for 30 days, the longest YouTube's policy allows (TTL index), and keeps explanations already written.
- Interface: Angular 19 with an interactive chessboard, a signal-based coach facade, a 300 ms wait that cancels outdated calls, the previous analysis greyed out while loading, and an error banner with "Retry".
- Delivery: docker compose starts 8 services (the interface served by nginx, the API, an indexer that fills Milvus on first start and then stops, MongoDB, Milvus with etcd and MinIO), with named volumes and keys in `.env`.

Choices and trade-offs:

- A graph with a fixed branch rather than an agent that picks its own tools: the choice depends on a known fact, so a rule is faster, free and always the same.
- A filter on the opening name rather than a similarity threshold: the Nimzo-Indian measurement shows a threshold would not have separated good and bad articles.
- Gemini Flash, free and good in French, instead of Mistral, the course's model, whose free tier no longer activated API keys during the project.
- The embedding model runs on CPU: the Docker image avoids several gigabytes of CUDA libraries.

## Next steps

- Show the Lichess moves straight away, then the explanation as soon as Gemini answers: on a position never seen before, everything currently waits for the language model.
- Add Wikichess articles beyond the 10 common openings in the database.
- Evaluate the explanations with Ragas on a set of annotated positions, to measure how faithful they are to the data received.
- Extend the tests to the other services.
- Start the measurement phase of the video study: read the chessboards in video frames, store each position with the second it appears, and return a link that starts at the right moment, all added to the MCP server as a new tool. Go criterion: 95% of boards read without a single error on 300 images.
