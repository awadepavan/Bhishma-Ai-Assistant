# Privy Stays

## Overview

Privy Stays is a hospitality brand operating villas, private stays, hotels,
resorts, and holiday properties.

Pavan works on the Privy Stays website as a Web Developer.

## Primary Work Areas

Pavan's responsibilities include:

- Frontend development
- Website maintenance
- CMS development
- Property management features
- API integrations
- SEO
- Technical SEO
- Performance optimization
- Responsive design
- Mobile optimization
- UI/UX improvements

## Technology Stack

Technologies used or worked with include:

- React.js
- Next.js
- TypeScript
- JavaScript
- Tailwind CSS
- shadcn/ui
- GSAP
- Payload CMS
- Fastify
- PostgreSQL
- Supabase
- Redis
- Firebase Authentication
- Vercel
- GitHub

## SEO Work

Pavan has worked on:

- Page titles
- Meta titles
- Meta descriptions
- Keyword targeting
- Alt text
- Internal SEO improvements
- Technical SEO
- Schema markup
- Sitemap
- robots.txt
- Search intent optimization
- Keyword cannibalization analysis

One important SEO keyword worked on is:

"Villas in Alibaug"

## Blog SEO

Pavan analyzed and optimized blog titles across the Privy Stays website.

One discovered issue was that the website template automatically appended
the Privy Stays brand name to blog titles.

This caused otherwise valid titles to exceed recommended title lengths.

The solution involved improving the template logic rather than unnecessarily
rewriting every title.

## Performance Optimization

Pavan has worked on improving:

- Mobile performance
- Largest Contentful Paint (LCP)
- Interaction to Next Paint (INP)
- First Contentful Paint (FCP)
- JavaScript execution
- Image loading
- Network payload
- Third-party scripts

A major goal has been improving mobile loading performance without negatively
affecting the desktop experience.

## CMS Improvements

Work and proposed improvements include:

- Property management
- Property import/export
- Guest management
- CSV export
- Sales-team read-only access
- Redirect management
- Schema markup
- Rich-text content areas
- Property gallery management

## Integrations

Pavan has also worked on external API integration requirements, including
hospitality/property-management integrations such as Stayflexi.

Sensitive credentials such as API keys are intentionally not stored in this
knowledge file.

---

## Architecture Principle

Frontend and backend stay separate:

- The frontend consumes an API
- The frontend never touches the database directly
- The CMS is separate from the user-facing website

## Project Timeline

| Date | Work |
|---|---|
| 26 May 2026 | Pavan joined Privy Stays; met JD Sir; team introduction; Agile vs Waterfall discussion; assigned BMAD methodology research |
| 26 May – 2 June 2026 | BMAD research — how it works, its positive aspects and its negative aspects. Report submitted 2 June 2026 |
| 3–6 June 2026 | Competitor research — how other hospitality websites work, and how Privy Stays should be designed |
| June 2026 onward | Website architecture, frontend, separate Payload backend, CMS, legacy content migration |
| July–August 2026 | Property pages, content structure, admin, search, booking, SEO, performance, media, schema, redirects |
| September 2026 | Security audit, Stayflexi and Cashfree integration, corporate offsites page, influencer marketing plan |

## Product Scope

A villa and resort booking site, focused on Alibaug and nearby destinations.
Roughly 38 properties initially.

Required pages: Home, Villas, Resorts, About, Contact, and legal pages.

Features: a sticky where/when/who search, filters, property galleries,
testimonials, WhatsApp and call links, OTP login, wishlist, list/grid switch,
referrals, group bookings, SEO, caching, security, admin, and performance.

### Destinations

Alibaug, Kashid, Mandwa, Nagaon, Karjat, Kurul.

### Property Examples

Blue Waves Resort, Rooftop Private Cabin, Frida Nest, St. Ricky's, Triangulla,
Circulla, Green Palm, Kylo, Rion, Elentra, Ziva, Story by the River, Coral Sand,
Coast House, CAVO, Casa Sereno, Casa De KTN, Atmana, Reed Field Cottage Villa,
Maison Villa.

## Separate Payload Backend

Built as a separate Payload CMS v3 backend with the existing frontend left
untouched — no frontend refactor, no routing changes, no UI or styling changes.

Planned collections: users, villas, hotels, bookings, testimonials, blogs,
media, globals, SEO, and blocks.

Setup problems encountered: npm registry timeouts, SWC native binding errors,
Node 24 and Node 22 issues, and Windows D-drive development paths.

## Property Import and Export

The requirement was to export and import *every* field of a property, not only
flat CSV-style fields. That meant supporting nested arrays, objects,
relationships, galleries, media, SEO, terms, nearby places, future fields, and
slug-based create-or-update.

## Legacy Content Migration

Roughly 128 linked pages needed migrating — content, images, title, slug and
formatting.

Proposed flow:

```text
CSV → crawler / script → Payload CMS → Next.js
```

Requirements: upload media, retries, logs, resume support, and no duplicates.

## Booking Flow — Stayflexi and Cashfree

Intended flow:

1. Check availability
2. Create a Stayflexi enquiry
3. Hold for 30 minutes
4. User pays through Cashfree
5. Verify the payment server-side
6. Call Stayflexi's external payment recording
7. Confirm the booking
8. Send a confirmation email

### The Recurring Problem

Some bookings stayed at `Enquiry` with a ₹0 amount even after a successful
Cashfree payment. The likely cause was the `recordExternalPayment` call being
missing or parked.

Diagnostic pattern:

- `attempts = 0` — the environment flag is off, the deploy is not updated, or
  recording is disabled
- `attempts >= 1` — a mapping or error problem, such as an unsupported payment
  instrument

The important environment flag is `STAYFLEXI_RECORD_PAYMENTS=true`.

### Payment Mapping

| Method | payment_type | payment_mode | Notes |
|---|---|---|---|
| UPI | `UPI` | `UPI` | `pg_name = CASHFREE`, `status = SUCCESS`, issuer optional |
| Card | `Credit Card` | `CREDIT CARD` | issuer such as VISA |

Other fields: `booking_source = CUSTOM_BE`,
`module_source = CUSTOM_BE_PAYMENT`,
`requires_post_payment_confirmation = "true"`, and the Cashfree payment gateway
id.

The initial mapper only supported `['upi']`, which parked card, netbanking,
wallet and other payment types. Card mapping was added; anything still unclear
is left unmapped until Stayflexi confirms the exact values.

### Stayflexi API Access

- Aatmana — property ID 35658
- Maison Villa, Alibag — property ID 41995

Gaurav is the Stayflexi-side contact for integration and access. Access for
Maison Villa required a follow-up email because the first request went
unanswered.

### `x-sf-api-key`

An API key header that authenticates requests between the Privy Stays backend
and the Stayflexi-related endpoint. Its purpose is to stop unknown clients from
calling sensitive payment-recording APIs.

### Confirmation Email

The booking confirmation email must be sent from Privy Stays, not from
Stayflexi. It carries the booking confirmation, property name, dates, guest
information, booking and payment details, and support contact information.

## Security Audit — 20 September 2026

Scope: the backend deployment, `privystays.com`, and both repositories.

No critical break was found in pricing integrity, Cashfree webhook
verification, the Firebase to Payload auth bridge, httpOnly JWT session
handling, or the core booking and payment flow.

### High-Severity Findings

| ID | Finding | Fix |
|---|---|---|
| VULN-01 | Insecure fallback JWT secret | Rotate the secret, fail closed, enforce a minimum secret strength |
| VULN-02 | Guests could potentially self-edit `pointsBalance`, `phone`, `email`, `referralCode` | Field-level access controls |
| VULN-05 | Outdated dependencies — Next.js, Payload, Sharp, Undici | Upgrade |
| VULN-07 | Unauthenticated reservation-create endpoint | Close the direct HTTP create path |
| VULN-12 | Missing rate limiting on auth, booking and sensitive endpoints | Add rate limiting |

### Medium-Severity Findings

Missing CSP, X-Frame-Options, X-Content-Type-Options, Referrer-Policy and
Permissions-Policy headers; an unauthenticated partner upload URL;
`Math.random` used for password generation; a latent SQL-injection possibility;
unauthenticated read-guard errors; `X-Powered-By` leakage; and a JSON-LD
injection possibility.

## Corporate Offsites Page

Route: `/corporate-offsites`. Targets companies and MNCs in Mumbai and Pune.

Style: brand-aligned, premium, minimal animations, corporate-friendly, and
SEO-focused.

- Hero CTA: "Plan my offsite" — white background with black text by default,
  pink background with white text on hover
- Exactly six curated properties
- The corporate page hides price and calendar; the property page shows
  Availability, Book/Enquire and Share

### Offsite Journey Timeline

A six-step timeline, refined over several iterations: reduce the container
height, keep all steps visible on desktop, move the "Scroll to explore the
journey" prompt, start the wave at step 1 and end it at the final step, raise
steps 2, 4 and 6, move the wave upward, change the background to white with
black text, use original-colour images, and preserve the existing structure.

### Corporate Footer

The Explore column mirrors the header navigation names; the Social Media column
lists platforms with links; the left side carries the logo and tagline.
Everything is editable through Payload CMS.

## Influencer Marketing Plan — September 2026

Goal: grow bookings. Target audience regions Mumbai and Pune; stay regions
Alibaug and Karjat.

Offer types considered: hosted stay, fixed fee, commission, hybrid, and a unique
discount or bonus code.

### Attribution Model

Each influencer gets a unique code or ID. The user applies the code, the booking
is stored, and the final booking is checked against Stayflexi while the payment
is checked against Cashfree.

Measured: clicks, enquiries, bookings, payment, cost per booking, revenue, and
retained bookings.

Reconciliation draws on three sources — the website, Cashfree and Stayflexi —
and must confirm that the code was applied, the payment was captured, the
booking was actually confirmed, and any cancellation or refund is accounted for.

### Pilot

A four-week pilot: shortlist, contract, content and stay, publish, attribute,
reconcile, and renew only if the economics work. A PowerPoint was produced for
this plan.

## SEO Detail

A blog-title audit covered 52 titles. The average rendered title length was
about 70.1 characters against a recommended target average of about 50.8, and
cannibalisation clusters were identified. The cause was the template appending
the "— Privy Stays" suffix, which needed conditional handling rather than
rewriting every title.

Hero meta direction: "We craft quiet private villas in Alibaug & Karjat".

## Performance Numbers

| Metric | Value |
|---|---|
| Mobile LCP | about 2.4 s, down from about 4.08 s reported earlier by Ubersuggest |
| Mobile score | about 96 |
| INP | about 337 ms, later about 405 ms |
| Goal | mobile load around 1 second |

## UI and Copy Rules

- Use "property" rather than "villa" in some contexts
- Sections: Food Menu, Experiences
- Property card heading changed from H3 to H1
- Property name bold, shown in full, font reduced by about 10px, wrapping allowed
- Property naming pattern: "Privy Stays {Property Name}"
- Menu rule: Story By The River uses the Karjat menu; all others use the Alibaug
  menu

## Open Bug — iPhone Booking

After selecting dates, signing in and entering information, the site still says
"Please sign in to complete your booking" on iPhone. Root-cause analysis and a
fix were in progress as of early October 2026.

## Details to Confirm Later

- Whether the iPhone booking bug has been resolved, and what the cause was
- Whether Stayflexi access for Maison Villa (41995) was granted
- Which of the security findings have been fixed and verified
- Whether the influencer pilot was run, and its results
