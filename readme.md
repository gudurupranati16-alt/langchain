# ShopBot — Deployment Guide

## Architecture

```
Vercel Cron (daily @ midnight UTC)
    └── POST /api/refresh
            ├── fetch FakeStore API → fresh products
            ├── rebuild FAISS index in memory
            └── upload index to Supabase Storage

Cold start / warm request
    └── download FAISS index from Supabase Storage → load into memory
```

---

## 1. Supabase Setup

1. Create a free project at https://supabase.com
2. Go to **Storage → Create bucket**
   - Name: `shopbot-index`
   - Public: **No** (private)
3. Go to **Project Settings → API**
   - Copy **Project URL** → `SUPABASE_URL`
   - Copy **service_role** key → `SUPABASE_SERVICE_KEY`

---

## 2. Environment Variables

Copy `.env.example` to `.env` and fill in:

| Variable               | Description                              |
|------------------------|------------------------------------------|
| `CEREBRAS_API_KEY`     | Your Cerebras API key                    |
| `SUPABASE_URL`         | `https://your-project.supabase.co`       |
| `SUPABASE_SERVICE_KEY` | Supabase service role key                |
| `SUPABASE_BUCKET`      | `shopbot-index` (or your bucket name)    |
| `CRON_SECRET`          | Any random string to protect /api/refresh|

---

## 3. Vercel Deployment

```bash
npm i -g vercel
vercel login
vercel --prod
```

Add each env variable in Vercel dashboard:
**Project → Settings → Environment Variables**

Or via CLI:
```bash
vercel env add CEREBRAS_API_KEY
vercel env add SUPABASE_URL
vercel env add SUPABASE_SERVICE_KEY
vercel env add CRON_SECRET
```

---

## 4. First-time Index Build

After deploying, trigger the first index build manually:

```bash
curl -X POST https://your-app.vercel.app/api/refresh \
  -H "Authorization: Bearer your_cron_secret"
```

This fetches products from FakeStore API, builds the FAISS index, and uploads it to Supabase.

---

## 5. Cron Schedule

Defined in `vercel.json`:
```json
"crons": [{ "path": "/api/refresh", "schedule": "0 0 * * *" }]
```

Runs daily at **midnight UTC**. Vercel sends the request with the `Authorization` header automatically — set `CRON_SECRET` in env vars and Vercel injects it.

> **Note:** Vercel Cron requires Pro plan for custom schedules. On Hobby plan the cron still runs but only once per day at a fixed time.

---

## 6. Local Development

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in your keys
cd backend
uvicorn app:app --reload --port 5000
```

API docs available at: http://localhost:5000/docs