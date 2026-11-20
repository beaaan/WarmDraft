# Fresh SMS set: collection and annotation guideline

**Purpose.** This set is the only test made of messages sent after the public dataset was collected (it ends 2026-08-03). We use it as a small stress test of every model, not as a benchmark.

**Target.** At least 100 messages, ideally with at least 30 spam/scam. Collection: Nov 20–25. Annotation and κ: Nov 25–27. Owner: member A.

## 1. What to collect

- SMS **received on or after 2026-08-04** on the phones of group members, or of people who agree to share them.
- **Include:** messages from brandnames (VIETTEL, VCB, MoMo, …), short codes, and unknown numbers.
- **Exclude:** personal conversations with people you know. These are private, and the public set has almost none.
- Copy the text exactly as received, typos and all. Don't fix diacritics or teencode.

## 2. Privacy, done before anything leaves the phone owner's hands

- Get the phone owner's agreement, written in the group chat, before taking their messages.
- Mask the message locally, by hand or with a local script. **Never paste unmasked messages into an LLM, a translator or any cloud tool.**
- Use the same masks as the public dataset:

| Replace | With |
|---|---|
| Person names | `[NAME]` |
| Money amounts | `[MONEY]` |
| Account, card, OTP, order and ID numbers | `[NUMBER]` |
| Dates | `[DATE]` |
| Times | `[TIME]` |
| Loyalty points | `[POINT]` |

- Keep the brand tags `[TB]` and `[QC]` exactly as they appear in the message; they are part of the text.
- Keep scam links, which are evidence. If a link contains a personal token, such as a tracking code tied to the recipient, keep only the domain.
- The file lives in `data/fresh/`, which git ignores. Only aggregate statistics and κ are published.

## 3. File format

One CSV, `data/fresh/fresh_sms.csv`, UTF-8:

| Column | Content |
|---|---|
| `msg_id` | `FR_001`, `FR_002`, … |
| `received_date` | `YYYY-MM-DD` |
| `sender_type` | `brandname`, `shortcode`, `mobile` or `unknown` |
| `text` | The masked message |
| `label_a`, `label_b` | Each annotator's label: 0 or 1 |
| `label` | Final label after adjudication |
| `note` | Why a case was hard (optional) |

## 4. Labels

Use the same definitions the LLM writer and the public dataset use.

**0 — ham (legitimate):**
- OTP codes and transaction alerts from a real bank or wallet brandname.
- Carrier notices (`[TB]`) such as subscriber verification, top-up results and package expiry, when sent from the carrier's brandname.
- **Lawful advertising**: a promotion from a registered brandname, usually marked `[QC]`. In the public dataset, 184 of 185 `[QC]` messages are ham.
- Delivery, appointment and service notifications.

**1 — spam_or_scam:**
- Impersonation of a bank, the police, a carrier, the tax office, a delivery company or a government office, asking for information, a login, a payment or a call back.
- Fake prizes, refunds and gifts ("trúng thưởng", "nhận quà", "hoàn tiền").
- Links asking you to log in, verify, unlock an account or install an app, when the sender is not the real organisation's brandname.
- Loan, job, investment, task-based ("làm nhiệm vụ") and gambling offers.
- Advertising sent from a personal mobile number. Unregistered advertising counts as spam.

**Hard cases:**

| Case | Label |
|---|---|
| A real promotion from a real brandname, even if annoying | 0 |
| A message that copies a bank's wording but comes from a mobile number or an unknown sender with a non-official link | 1 |
| You can't tell whether the sender is real | Label from the text alone, as the model would, and write `uncertain sender` in `note` |
| A message that is neither SMS nor Vietnamese, e.g. an English OTP | Keep it and label as usual |

## 5. Procedure

1. Member A collects and masks the messages and fills every column except the labels.
2. **Two annotators label independently**, without seeing each other's labels and without seeing any model's prediction. Use two members other than whoever wrote the masked file, or A plus one other member.
3. Compute Cohen's κ on `label_a` against `label_b` with `sklearn.metrics.cohen_kappa_score`. Report κ, the agreement rate and the number of disagreements.
4. Adjudicate: the third member reads each disagreement, picks the final `label` and writes the reason in `note`.
5. Freeze the file. No model may be run on it until it is frozen, and no label may change afterwards.

**Report in the slides:** number of messages, class balance, sender-type mix, κ, and two anonymised examples of disagreements with how they were resolved.
