# Oelala Deployment Checklist

Use this checklist when deploying the Oelala platform to production.

## Pre-Deployment

- [ ] Review all code changes in PR
- [ ] Verify frontend builds successfully
- [ ] Read docs/MIGRATION_GUIDE.md (for database setup)
- [ ] Backup Supabase database
- [ ] Test in staging environment (if available)

## Database Migration

**For complete database setup, see `docs/MIGRATION_GUIDE.md`**

### Quick Migration Checklist

- [ ] Open Supabase SQL Editor
- [ ] Run migrations in order (001-006):
  - [ ] 001_credits_system.sql (user_credits, credit_transactions, credit_packages)
  - [ ] 002_published_media.sql (published_media, published_media_likes)
  - [ ] 003_admin_system.sql (admin columns and functions)
  - [ ] 004_api_keys.sql (api_keys)
  - [ ] 005_user_profiles.sql (profiles)
  - [ ] 006_user_media.sql (user_media, gallery)
- [ ] Verify all tables created (run verification queries from MIGRATION_GUIDE.md)
- [ ] Verify RLS policies enabled
- [ ] Verify triggers created

## Grant Initial Admin Access

- [ ] Identify user to grant admin access
- [ ] Get user ID from Supabase auth.users table
- [ ] Run SQL: `UPDATE user_credits SET is_admin = true WHERE user_id = 'USER_ID';`
- [ ] Verify: `SELECT is_admin FROM user_credits WHERE user_id = 'USER_ID';`
- [ ] Document admin user in secure location

## Backend Deployment

- [ ] Merge PR to main branch
- [ ] Deploy backend changes
- [ ] Restart backend service: `sudo systemctl restart oelala-api`
- [ ] Check backend logs: `journalctl -u oelala-api -f`
- [ ] Verify no errors in logs
- [ ] Test admin check endpoint: `curl -X GET /api/admin/check` (should return 401)

## Frontend Deployment

- [ ] Confirm `src/frontend/.env.production` defines `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY` and `VITE_SENTRY_DSN` (Vite inlines them at build time; missing Supabase keys disable auth and a missing Sentry DSN silently disables reporting)
- [ ] Build frontend in a checkout that holds `src/frontend/.env.production`: `npm run build`
- [ ] Deploy frontend build
- [ ] Clear CDN cache (if applicable)
- [ ] Verify no console errors and no "Supabase credentials not configured" warning

## Verification

- [ ] Log in with admin account
- [ ] Verify "Admin" section appears in sidebar
- [ ] Click "Admin Panel" (crown icon)
- [ ] Verify admin panel loads without errors
- [ ] Check system statistics display correctly
- [ ] Verify user list loads with pagination

## Functional Testing

- [ ] **Search**: Test user search by email
- [ ] **Filter**: Test tier filter (free/pro/vip)
- [ ] **Pagination**: Navigate through user pages
- [ ] **Expand Details**: Click user row to expand
- [ ] **Credit Adjustment**:
  - Click "Adjust Credits"
  - Add 10 credits with reason "Test"
  - Verify balance updates
  - Check transaction appears in history
- [ ] **Tier Change**:
  - Select different tier from dropdown
  - Verify tier badge updates
- [ ] **VIP Toggle**:
  - Click "Grant VIP"
  - Verify crown icon appears
  - Click "Remove VIP"
  - Verify crown icon disappears
- [ ] **Transaction History**: Verify transactions display correctly

## Security Testing

- [ ] **Non-Admin Access**:
  - Log in with non-admin account
  - Verify "Admin" section NOT in sidebar
  - Try to access `/api/admin/users` (should return 403)
- [ ] **Unauthenticated Access**:
  - Log out
  - Try to access `/api/admin/users` (should return 401)
- [ ] **Audit Trail**:
  - Make credit adjustment
  - Verify transaction logged in `credit_transactions`
  - Verify `type='admin'` and `reference_id` contains admin ID

## Documentation

- [ ] Update internal wiki with admin panel location
- [ ] Share ADMIN_QUICK_REFERENCE.md with admins
- [ ] Set up admin action monitoring (optional)
- [ ] Document admin users and their responsibilities

## Post-Deployment

- [ ] Monitor backend logs for 24 hours
- [ ] Check for any error reports from admins
- [ ] Create second admin user (backup)
- [ ] Set up alerts for admin actions (optional)

## Rollback Plan

If issues occur, rollback with:

```sql
-- Remove admin columns (WARNING: Deletes admin data!)
ALTER TABLE user_credits
DROP COLUMN tier,
DROP COLUMN is_vip,
DROP COLUMN is_admin;

-- Drop functions
DROP FUNCTION IF EXISTS admin_grant_credits;
DROP FUNCTION IF EXISTS admin_update_tier;
DROP FUNCTION IF EXISTS admin_toggle_status;

-- Drop policies
DROP POLICY IF EXISTS "Admins can view all user credits" ON user_credits;
DROP POLICY IF EXISTS "Admins can update any user credits" ON user_credits;
DROP POLICY IF EXISTS "Admins can view all transactions" ON credit_transactions;
```

Then redeploy previous backend/frontend versions.

## Support

- [ ] Admin Panel Docs: `docs/ADMIN_PANEL.md`
- [ ] Migration Guide: `docs/ADMIN_MIGRATION_GUIDE.md`
- [ ] Quick Reference: `docs/ADMIN_QUICK_REFERENCE.md`
- [ ] Backend Logs: `journalctl -u oelala-api -f`

## Sign-Off

- [ ] Deployment completed by: _______________
- [ ] Date: _______________
- [ ] Tested by: _______________
- [ ] Approved by: _______________

## Notes

_Add any deployment notes, issues encountered, or deviations from the plan:_

---
