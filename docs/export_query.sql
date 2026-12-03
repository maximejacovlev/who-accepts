-- Read-only export used to build data/raw/connections_pseudo.csv (run once in the Supabase SQL editor, 3 Dec 2026).
-- One row per contact's FIRST LinkedIn connection request. Identifiers are hashed inside the query;
-- names, e-mails, profile URLs, cities and message texts are never selected.
with s as (
  select distinct on (contact_id) contact_id, org_id, occurred_at sent_at, time_precision sent_prec, (metadata ? 'bulk') bulk
  from activities where type='connection_sent' and contact_id is not null order by contact_id, occurred_at),
ev as (select contact_id, type, min(occurred_at) t from activities
       where type in ('connection_accepted','message_sent','reply_received','meeting_booked','email_replied') group by 1,2),
orgs as (select org_id, 'client_' || chr(64 + row_number() over (order by min(created_at))::int) lbl from contacts group by org_id),
comp as (select company_id, count(*) n from contacts group by 1)
select md5('<salt>' || c.id::text) cid, o.lbl org, md5('<salt>' || coalesce(c.company_id::text,'none')) company, comp.n company_contacts,
  s.sent_at, s.sent_prec, s.bulk,
  (select t from ev where ev.contact_id=c.id and type='connection_accepted') accepted_at,
  (select time_precision from activities a where a.contact_id=c.id and a.type='connection_accepted' order by occurred_at limit 1) acc_prec,
  (select t from ev where ev.contact_id=c.id and type='message_sent') msg_at,
  (select t from ev where ev.contact_id=c.id and type='reply_received') reply_at,
  (select t from ev where ev.contact_id=c.id and type in ('meeting_booked','email_replied') order by t limit 1) other_pos_at,
  c.job_title, c.country, co.industry company_industry, md5('<salt>' || coalesce(c.source_id::text,'none')) source, c.score, c.tags, c.status::text status,
  c.created_at contact_created_at, (c.import_id is not null) imported,
  exists(select 1 from linkedin_profile_views v where v.contact_id=c.id and v.captured_at < s.sent_at) viewed_before,
  (select count(*) from activities a where a.contact_id=c.id and a.type='connection_sent') n_sent_events,
  exists(select 1 from activities a where a.contact_id=c.id and a.type='already_connected') already_connected
from s join contacts c on c.id=s.contact_id join orgs o on o.org_id=c.org_id
left join companies co on co.id=c.company_id left join comp on comp.company_id=c.company_id
order by s.sent_at;
-- job_title is exported for LOCAL feature extraction only (src/features.py) and never published.
