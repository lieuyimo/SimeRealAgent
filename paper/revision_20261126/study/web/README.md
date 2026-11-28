# Operator Recovery Study — browser front end

Standalone front end for the controlled **2-condition × 3-scenario** operator
study. Vanilla HTML/CSS/JS, no build step, no external assets, no analytics,
and no response data in browser storage.

## Files

| File | Purpose |
| --- | --- |
| `index.html` | Static shell and landmarks. |
| `styles.css` | Fixed 1360 × 840 stage, cards, forms, focus and status styles. |
| `app.js` | API client, state routing, timer, ratings, post questionnaire. |
| `README.md` | This document. |

## Design and behavior

- The stage is a fixed **1360 × 840** layout scaled down to fit the window
  (never scaled above 1). The two decision cards are always side by side and
  share the same grid cell height.
- The left card is the **Failure panel**: failure stage, displayed height,
  scene parameters, and system feedback. It is shown in both conditions.
- The right card is the **Belief panel**. In C1 it shows the explicit
  “No belief data in this condition” placeholder. In C2 it shows the four
  stage PoF bars, stage uncertainty values, the 70–82 mm height ribbon,
  REALIGN delta, and REPICK delta. A C1 status response never renders a panel,
  even if the server includes one.
- No correct action, recommendation, star, ranking, or “do this” marker is
  fetched or rendered. The three action buttons are styled identically and are
  only enabled after `/api/start` returns an active round.
- A 90-second timer starts from the server’s `remaining_sec` after the round
  starts. It shows `mm:ss`; at 0 it records **one** time-out. The timer is
  suspended while a choice is in flight, and the server remains authoritative.
- Choosing one action immediately locks the buttons and opens the rating
  dialog with the neutral text **“Recorded. Please rate this round.”**
  (A timed-out round uses “Time is up. Please rate this round.”)
- Six NASA-TLX sliders (0 = best, 100 = worst) and one trust slider
  (0 = no trust, 100 = complete trust) are required. A slider counts as
  answered only after pointer or keyboard interaction; its default midpoint
  is not submitted as an untouched answer.
- After all rounds, the post form requires all 12 Jian-style trust items
  (0–100, raw values), a one-line manipulation check, and the debrief
  acknowledgement. A successful post must return a `complete` status before
  the completion screen is shown.
- Practice rounds display the banner **“PRACTICE (not scored)”**.
- The participant code is validated as exactly `P000`–`P999`. The input has no
  length truncation, so `P1000` is rejected rather than silently becoming
  `P100`. On reload the client reads the saved code and calls `/api/status` to
  resume automatically.
- `localStorage` contains **only** the participant code under
  `operator_recovery_study_participant`. Choices, confidence, TLX, trust, Jian,
  manipulation text, and status objects are never written to browser storage.
- Condition, scenario, and vignette identifiers are deliberately not shown to
  participants. The condition is manipulated by the right-hand card content.
  This avoids priming and pattern learning. Feedback and model notes are shown
  verbatim as server evidence / experimental stimuli.

## API contract used by the client

All requests are `POST` with `Content-Type: application/json` to the same
origin. Responses are status objects. Paths are absolute (`/api/...`), so the
study server must serve this directory at `/`.

| Endpoint | Request body |
| --- | --- |
| `/api/status` | `{participant}` |
| `/api/start` | `{participant, round, request_id}` |
| `/api/choose` | `{participant, round, request_id, choice, confidence}` |
| `/api/rate` | `{participant, round, request_id, tlx:{mental,physical,temporal,performance,effort,frustration}, trust}` |
| `/api/post` | `{participant, request_id, jian:[12 ints 0–100], manipulation, debrief_ack}` |
| `/api/timeout` | `{participant, round, request_id}` |

`choice` is exactly `REALIGN`, `REPICK`, or `CONTINUE`. `confidence`, all TLX
items, `trust`, and all Jian items are integers from 0 to 100.

Expected status fields:

```text
state: "ready"|"active"|"chosen"|"timed_out"|"rated"|"complete"
round, n_rounds, n_completed, practice, scored
condition: "C1"|"C2"; scenario: "S1"|"S2"|"S3"; vignette_id
scene: { source_xy, target_xy, table_z_m, barrier_m, mass_scale, friction,
         displayed_height_mm, failure_stage, feedback }
panel: null | { stage_pof:{grasp,lift,transport,insert},
                stage_uncertainty:{grasp,lift,transport,insert},
                height_mm, band_mm:[70,82],
                realign_delta, repick_delta, notes }
remaining_sec
```

The client allow-lists these fields before rendering. Additional status fields
are ignored and never inserted into the DOM. `/api/status` has no `request_id`;
all other endpoints require one.

`state` routing:

| State | Client behavior |
| --- | --- |
| `ready` | Shows the round and a **Start timed round** button; action controls disabled. |
| `active` | Starts the countdown from `remaining_sec`; action controls enabled. |
| `chosen` / `timed_out` | Locks action controls and opens the rating dialog, unless ratings were already submitted for this round in the current page. |
| `rated` | Shows a short “Ratings recorded” interstitial with Continue, which re-reads status. |
| `complete` | Shows the post form, or completion when `post_done` is true / after a confirmed post. |

If `/api/rate` returns 2xx but the returned status still reports `chosen` or
`timed_out`, the client **does not claim the round is rated**. It re-reads
status once and shows a neutral “Ratings submitted. The server has not advanced”
waiting screen. In-memory state prevents reopening the rating dialog for that
round during the same page session. A reload loses that guard, so the backend
must advance the status after recording ratings.

## Request IDs, errors, and retries

- Request IDs are random 8–64 character strings matching
  `[A-Za-z0-9_-]+` (prefix + UUID, with a non-crypto fallback).
- `/api/status` (no ID) and `/api/start` are retried automatically with a new
  request ID on network errors, 408/429, and 5xx responses.
- `/api/timeout` is **not** automatically retried. At 0 it is called once; if
  the response is lost, the client reconciles through `/api/status` (and, if
  the server still reports the round active at 0, offers explicit Retry
  time-out / Check status actions).
- `/api/choose`, `/api/rate`, and `/api/post` are not automatically retried.
  After an ambiguous failure the client re-reads `/api/status` before offering
  another submission. Manual choose/rate retries use a new request ID.
- `/api/post` is treated as non-idempotent. If a response is lost, only an
  explicit status `post_done: false` unlocks the form for resubmission. A
  missing `post_done` is treated as **unknown**, and the form remains locked
  with a Check status action and an instruction not to resubmit. This is why
  the backend should expose a boolean `post_done`.
- The post form keeps the same request ID across a resubmission of that form
  (it resets only after a definitive 4xx rejection). This lets a backend that
  deduplicates by `request_id` suppress a duplicate questionnaire if the first
  response was lost. Backends without request-ID dedupe should enforce one post
  per participant.
- Server errors are displayed as text in a role-alert banner (round actions) or
  inline role-alert error (rating/post forms). Error text is never injected as
  HTML.
- Buttons are disabled while a request is in flight, and `aria-busy` is set on
  the stage.

## Serving

The API is POST-based, so **`python3 -m http.server` is not sufficient** for a
study session. It serves only GET/HEAD and does not implement `/api/*`. Use the
Python study server that implements this contract and point its static root at
this directory, with `GET /` returning `index.html`. Serve `styles.css` and
`app.js` from the same origin as UTF-8, and keep `/api/*` on that origin (no
CORS is configured). For a visual-only preview, a static server can serve the
files, but all API calls will fail. No npm install, bundler, CDN, or external
font is required.

## Integration assumptions and caveats

1. **`post_done` should be a boolean.** The base status contract has no field
   that distinguishes “all rounds rated, post pending” from “post submitted”
   after a reload. The client honours an optional `post_done` (or
   `post_completed`) with three states: `true` (completion), `false` (post
   pending; resubmission may be allowed after an ambiguous failure), and
   missing (unknown; never auto-resubmit). Without `post_done`, reload after a
   submitted post shows the post form again, and a lost post response leaves
   the form locked pending a status check. Add `post_done` to `/api/status` for
   reliable resume and recovery.
2. **`/api/rate` must advance the state.** If it returns `chosen`/`timed_out`
   forever, the waiting screen persists and a reload can reopen the rating
   dialog. Return `rated`, the next round state, or `complete` after recording
   ratings.
3. **A timed-out round must accept `/api/rate`.** The client opens the rating
   dialog for both `chosen` and `timed_out`. If the backend rejects ratings
   after time-out, the participant would be stranded.
4. **Idempotency.** `/api/start` is assumed safe to repeat for a round.
   `/api/choose` and `/api/rate` are assumed to record at most the first choice
   / one rating set per round, but the client still does not auto-retry them and
   reconciles via status first. `/api/post` must not be auto-retried.
5. **Panel data.** `stage_pof` may be fractions (all values ≤ 1) or percentages
   (0–100); the client detects the scale per panel. `band_mm` falls back to
   `[70, 82]` and the height axis is fixed at 50–120 mm. Missing values render
   as “Not reported” or “—”, not as invented evidence.
6. **Timer fallback.** If an active status omits `remaining_sec`, the client
   falls back to 90 seconds. Ready rounds show a static `01:30` limit. The
   local deadline is suspended when a choice request is in flight; if that
   request succeeds, no time-out is sent; if it fails and the server still
   reports an active round at 0, a single time-out is recorded.
7. **Scales.** NASA-TLX values are sent raw with 0 = best and 100 = worst for
   all six items. Trust is 0–100. Jian values are sent raw in item order; the
   client does **not** reverse-score negatively worded items. The manipulation
   check is a single-line string; `debrief_ack` is sent as `true`.
8. **Confidence.** The confidence slider defaults to 50 and is always included
   in `/api/choose`; unlike the rating/post sliders, it does not require an
   explicit pointer/keyboard interaction. This matches the stated
   “disable until started / after a choice” control rule.
9. **Feedback and notes are experimental stimuli.** `scene.feedback` and
   `panel.notes` are rendered verbatim because they are part of the C1/C2
   manipulation. The interface itself adds no recommendation. Do not place a
   scored correct action in these fields; the backend must not use them as a
   covert answer channel.
10. **Displayed identifiers.** `condition`, `scenario`, and `vignette_id` are
    kept out of participant-facing copy. The condition is identifiable only by
    the belief-panel presence (and by the server logs).
11. **No response persistence.** Reloading during a rating/post form loses
    unsent slider values by design; only the server-side recorded events resume.

## Manual test checklist

Use a mock or the real Python study server; keep this short and repeatable.

1. **Gate:** `P001`/`p001` accepted; `P12`, `P1000`, `R001`, `abc` rejected.
   A saved valid code auto-resumes after reload via `/api/status`.
2. **Round layout:** two equal-height cards. Failure stage, displayed height,
   six parameters, and feedback are visible. Ready state disables the three
   actions and confidence, shows the start button, and displays `01:30`.
3. **C1 vs C2:** C1 shows “No belief data in this condition” and no panel even
   if `panel` is present. C2 shows four PoF bars with numeric values and
   uncertainty, the height ribbon with the 70–82 band, and REALIGN/REPICK
   deltas. No star, ranking, or recommended action appears.
4. **Timer and choice:** start enables actions and counts down `mm:ss` from the
   server. A choice locks controls and sends one choice + integer confidence;
   the exact neutral rating message appears. Rapid clicks do not send two
   choices.
5. **Ratings:** all seven sliders must be explicitly set before Submit enables.
   Submitting sends the six TLX keys and trust. If the server still reports
   `chosen`/`timed_out`, the client shows the waiting screen and does not
   reopen the rating form during that page session.
6. **Time-out:** at 0 exactly one `/api/timeout` request is made. If it fails,
   the client checks status; active-at-0 shows Retry/Check, while timed-out
   opens the rating dialog. A choice in flight at 0 is not double-recorded.
7. **Resume:** reload in `active`, `chosen`, `timed_out`, `rated`, and `complete`
   states; status is re-read and the correct screen/timer is restored.
8. **Post:** all 12 Jian items, the one-line manipulation check, and the
   debrief checkbox are required. A successful post returns a valid `complete`
   status; a non-complete status does not show success. A lost response with
   `post_done` true completes, `false` unlocks, and missing remains locked.
   A resubmission of the same form reuses its post request ID.
9. **Errors/privacy:** 500/network errors are visible; safe start/status calls
   retry, timeout/choose/rate/post do not auto-retry; ambiguous mutations
   reconcile via status first. Only `/api/*` is requested, the status allow-list
   drops extra fields, and `localStorage` holds only the participant code.
10. **Accessibility/layout:** keyboard/focus works through gate, card scroll
    regions, actions, rating dialog, post form, and footer; dialog focus is
    trapped and backgrounds are inert; status is text + color; the stage scales
    without reflow and both cards remain equal at 1360 × 840.
11. **Static checks:** `node --check app.js` and
    `xmllint --html --noout index.html` pass; CSS braces balance.

## Validation performed

- `node --check app.js` — passed (Node v22).
- `xmllint --html --noout index.html` — passed.
- CSS brace balance check — passed.
- No browser was launched.
