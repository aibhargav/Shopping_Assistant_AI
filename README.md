# ShopMate AI

A multi-agent shopping assistant built with FastAPI, LangGraph, and Amazon India / Flipkart marketplace discovery.

## Setup

1. Create and activate a virtual environment.
2. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   playwright install chromium
   ```

3. Copy `.env.example` to `.env` and configure your LLM provider and API key.
4. Start the application:

   ```bash
   uvicorn main:app --reload
   ```

5. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Conversation persistence

For durable conversations, configure `DATABASE_URL` with a PostgreSQL connection string, for example:

```env
DATABASE_URL=postgresql://postgres:password@localhost:5432/shopmate
```

The application initializes LangGraph's PostgreSQL checkpoint tables at startup. Keep the database credentials private and restrict database access to trusted application services.

If `DATABASE_URL` is omitted, ShopMate uses an in-memory checkpointer. This is convenient for local testing, but conversations are lost when the backend process restarts.

## Live agent progress and product cards

The web interface uses `POST /chat/stream` (Server-Sent Events) to receive LangGraph node updates. The original `POST /chat` JSON endpoint remains available.

Product cards use values extracted from marketplace search results. Image URLs, ratings, prices, and seller links are optional because marketplaces do not expose every field on every result. Always verify current price, availability, and specifications on the seller's product page.

## Useful checks

Run the persistent workflow tests:

```bash
python -m unittest -v test_persistent_workflow.py
```

Check backend health at `/health`.
