### Documentation
- Record that the production frontend build needs the untracked `src/frontend/.env.production` (Vite inlines the Supabase/Sentry config); a fresh worktree without it builds a bundle with auth disabled. The deployment checklist now checks the env file and the "Supabase credentials not configured" console warning.
