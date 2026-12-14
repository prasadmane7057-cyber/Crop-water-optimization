# Crop-water-optimization

## Vercel deployment

Use the Flask framework preset, project root `./`, and install command
`pip install -r requirements.txt`. Leave the build and output directory settings
empty.

Set these environment variables in Vercel for Production and Preview:

- `FLASK_SECRET_KEY`: a newly generated random key. Do not commit or share it.
- `DATABASE_URL`: the Supabase Postgres transaction-pooler connection string.
  Keep it secret; SQLite is only used for local development.

The app creates its tables when it starts. Existing records in a local SQLite
database are not copied to Supabase automatically.