"""PREREG Part 5 Follow-up Amendment (T21): Zero-Export Local Multilingual Dense Encoder Baseline.

Evaluates `intfloat/multilingual-e5-base` (pinned commit d128750597153bb5987e10b1c3493a34e5a4502a,
278M params, 768-d mean-pooled L2-normalized embeddings, fp16, strictly local, zero raw text export)
across all 11 evaluation panels (9 official splits + vi_sms/{dedup_grouped, heldout_batch}):
  - e5_name     : zero-label cosine similarity using domain + humanized label names
  - e5_desc     : zero-label cosine similarity using exact per-class clauses from SPECS[ds].description
  - e5_desc_vi  : literal Vietnamese translation of SPECS[ds].description clauses (VI panels only)
  - e5_proto    : few-shot nearest-centroid cosine prototype on frozen E5 embeddings (b in 8,16,64,256; seeds 0..9)
  - e5_lr_c10   : few-shot L2 LogisticRegression(C=10.0) linear probe on frozen E5 embeddings (b in 8,16,64,256; seeds 0..9)

Output: results/p5_zeroshot_embed.csv
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

from warmdraft import data, runner
from warmdraft.metrics import evaluate

MODEL_ID = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN = 256
BATCH = 64
TEMP = 0.05
FEWSHOT_BUDGETS = (8, 16, 64, 256)
SEEDS = range(10)

PANELS: list[tuple[str, str]] = [
    ("vi_sms", "official"),
    ("vi_sms", "dedup_grouped"),
    ("vi_sms", "heldout_batch"),
    ("vi_ocd", "official"),
    ("sst2", "official"),
    ("ag_news", "official"),
    ("vsfc_topic", "official"),
    ("vsmec", "official"),
    ("vihsd", "official"),
    ("banking77", "official"),
    ("dbpedia14", "official"),
]

# Exact per-class definitions derived strictly from SPECS[ds].description in src/warmdraft/data.py.
CLASS_DESC_EN: dict[str, list[str]] = {
    "vi_sms": [
        "Vietnamese SMS message. Legitimate message, including OTP codes, bank and carrier notifications, and lawful advertising.",
        "Vietnamese SMS message. Unsolicited spam or fraud attempt, e.g. impersonating banks, police or carriers, fake prizes, suspicious links, loan or job scams.",
    ],
    "vi_ocd": [
        "Vietnamese customer review of a product or app from e-commerce sites. The review reports no problem.",
        "Vietnamese customer review of a product or app from e-commerce sites. The review reports a problem, defect, bad service or unmet expectation, even if it also praises something.",
    ],
    "sst2": [
        "English movie review. The text expresses a negative opinion of the film.",
        "English movie review. The text expresses a positive opinion of the film.",
    ],
    "ag_news": [
        "English news article about world, international affairs, politics, conflicts.",
        "English news article about sports.",
        "English news article about business, companies, markets, economy.",
        "English news article about science, technology, internet, computing.",
    ],
    "vsfc_topic": [
        "Vietnamese student feedback about university courses regarding the lecturer, the instructor or their teaching.",
        "Vietnamese student feedback about university courses regarding the training program, course content, curriculum or course organisation.",
        "Vietnamese student feedback about university courses regarding facility, classrooms, equipment or other physical resources.",
        "Vietnamese student feedback about university courses outside lecturer, training program, or facility.",
    ],
    "vsmec": [
        "Vietnamese social media comment expressing enjoyment, pleasure or amusement.",
        "Vietnamese social media comment expressing sadness, sorrow or disappointment.",
        "Vietnamese social media comment expressing anger, irritation or rage.",
        "Vietnamese social media comment expressing fear, anxiety or alarm.",
        "Vietnamese social media comment expressing disgust, revulsion or strong aversion.",
        "Vietnamese social media comment expressing surprise, astonishment at the unexpected.",
        "Vietnamese social media comment with no identifiable emotion from enjoyment, sadness, anger, fear, disgust, or surprise.",
    ],
    "vihsd": [
        "Vietnamese social media comment. Neither offensive nor hateful.",
        "Vietnamese social media comment. Insulting, abusive or profane language without a targeted hateful attack.",
        "Vietnamese social media comment. Language that attacks or demeans a targeted person or group.",
    ],
    "dbpedia14": [
        "English encyclopedia description of a company, business organisation.",
        "English encyclopedia description of an educational institution, school or university.",
        "English encyclopedia description of an artist, creator or performer.",
        "English encyclopedia description of an athlete, sportsperson.",
        "English encyclopedia description of an office holder, person holding public office.",
        "English encyclopedia description of a mean of transportation, vehicle or transport type.",
        "English encyclopedia description of a building, constructed structure.",
        "English encyclopedia description of a natural place, geographical feature.",
        "English encyclopedia description of a village, settlement.",
        "English encyclopedia description of an animal, animal species or taxon.",
        "English encyclopedia description of a plant, plant species or taxon.",
        "English encyclopedia description of an album, recorded music release.",
        "English encyclopedia description of a film, motion picture.",
        "English encyclopedia description of a written work, book, publication or other literary work.",
    ],
}

# Literal Vietnamese translations of the exact same SPECS[ds].description clauses for the 5 VI datasets.
CLASS_DESC_VI: dict[str, list[str]] = {
    "vi_sms": [
        "Tin nhắn SMS tiếng Việt hợp lệ, bao gồm mã OTP, thông báo ngân hàng và nhà mạng, và quảng cáo hợp pháp.",
        "Tin nhắn SMS tiếng Việt rác hoặc lừa đảo không mong muốn, ví dụ mạo danh ngân hàng, công an hoặc nhà mạng, trúng thưởng giả, đường link đáng ngờ, lừa đảo vay tiền hoặc việc làm.",
    ],
    "vi_ocd": [
        "Đánh giá của khách hàng tiếng Việt về sản phẩm hoặc ứng dụng. Đánh giá không báo cáo vấn đề nào.",
        "Đánh giá của khách hàng tiếng Việt về sản phẩm hoặc ứng dụng. Đánh giá phản ánh vấn đề, lỗi sản phẩm, dịch vụ kém hoặc không đạt kỳ vọng, ngay cả khi có lời khen.",
    ],
    "vsfc_topic": [
        "Phản hồi của sinh viên tiếng Việt về môn học đại học liên quan đến giảng viên hoặc cách giảng dạy.",
        "Phản hồi của sinh viên tiếng Việt về môn học đại học liên quan đến chương trình đào tạo, nội dung môn học, giáo trình hoặc cách tổ chức lớp học.",
        "Phản hồi của sinh viên tiếng Việt về môn học đại học liên quan đến cơ sở vật chất, phòng học, thiết bị hoặc điều kiện vật lý khác.",
        "Phản hồi của sinh viên tiếng Việt về môn học đại học thuộc chủ đề khác ngoài giảng viên, chương trình đào tạo và cơ sở vật chất.",
    ],
    "vsmec": [
        "Bình luận mạng xã hội tiếng Việt thể hiện cảm xúc vui vẻ, hài lòng hoặc thích thú.",
        "Bình luận mạng xã hội tiếng Việt thể hiện cảm xúc buồn bã, đau khổ hoặc thất vọng.",
        "Bình luận mạng xã hội tiếng Việt thể hiện cảm xúc tức giận, bực bội hoặc phẫn nộ.",
        "Bình luận mạng xã hội tiếng Việt thể hiện cảm xúc sợ hãi, lo lắng hoặc hoảng hốt.",
        "Bình luận mạng xã hội tiếng Việt thể hiện cảm xúc ghê tởm, khinh bỉ hoặc phản cảm mạnh.",
        "Bình luận mạng xã hội tiếng Việt thể hiện cảm xúc ngạc nhiên, bất ngờ trước điều không ngờ tới.",
        "Bình luận mạng xã hội tiếng Việt không thể hiện rõ cảm xúc nào trong sáu cảm xúc trên.",
    ],
    "vihsd": [
        "Bình luận mạng xã hội tiếng Việt sạch, không xúc phạm và không thù ghét.",
        "Bình luận mạng xã hội tiếng Việt có ngôn từ xúc phạm, chửi bới hoặc thô tục nhưng không tấn công thù ghét vào cá nhân hay nhóm cụ thể.",
        "Bình luận mạng xã hội tiếng Việt có ngôn từ thù ghét, tấn công hoặc hạ thấp một cá nhân hay nhóm người cụ thể.",
    ],
}

DOMAIN_SHORT: dict[str, str] = {
    "vi_sms": "Vietnamese SMS",
    "vi_ocd": "Vietnamese customer review",
    "sst2": "English movie review",
    "ag_news": "English news article",
    "vsfc_topic": "Vietnamese university course feedback",
    "vsmec": "Vietnamese social media emotion",
    "vihsd": "Vietnamese social media moderation",
    "banking77": "Digital banking customer support intent",
    "dbpedia14": "English encyclopedia entity",
}


def class_prompts(ds: str, mode: str) -> list[str]:
    spec = data.SPECS[ds]
    if mode == "e5_name":
        dom = DOMAIN_SHORT[ds]
        return [f"query: {dom}: {lbl.replace('_', ' ')}" for lbl in spec.label_names]
    if mode == "e5_desc":
        if ds == "banking77":
            return [
                f"query: English customer-support message sent to a digital bank chat. Customer intent: {lbl.replace('_', ' ')}."
                for lbl in spec.label_names
            ]
        return [f"query: {c}" for c in CLASS_DESC_EN[ds]]
    if mode == "e5_desc_vi":
        return [f"query: {c}" for c in CLASS_DESC_VI[ds]]
    raise ValueError(mode)


@torch.no_grad()
def encode_texts(model, tok, texts: list[str], batch_size: int = BATCH) -> np.ndarray:
    """Mean-pooled L2-normalized embeddings in fp16 on GPU, returned as float32 (N, D)."""
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    # Sort by length to minimize padding overhead, then restore original order.
    order = np.argsort([len(t) for t in texts])
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch_txt = [texts[i] for i in idx]
        enc = tok(batch_txt, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        enc = {k: v.to(DEVICE, non_blocking=True) for k, v in enc.items()}
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda")):
            h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = F.normalize(pooled, p=2, dim=1)
        out[idx] = pooled.cpu().numpy()
    return out


def softmax_np(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    runner.single_thread()
    out_path = data.ROOT / "results" / "p5_zeroshot_embed.csv"
    t_all = time.time()

    print(f"[T21] Loading {MODEL_ID} @ {REVISION} on {DEVICE}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION).to(DEVICE)
    model.eval()

    # Cache text encodings by dataset+text so vi_sms schemes share identical text embeddings cleanly.
    rows: list[dict] = []

    for ds, scheme in PANELS:
        t0 = time.time()
        split = data.load(ds, scheme)
        prep = runner.prepare(ds, scheme)
        n_classes = prep.n_classes

        # Encode test texts once with E5 passage prefix
        test_passages = [f"passage: {t}" for t in split.test["text"].tolist()]
        X_test_e = encode_texts(model, tok, test_passages)

        # Zero-label cosine classifiers
        modes = ["e5_name", "e5_desc"] + (["e5_desc_vi"] if ds in CLASS_DESC_VI else [])
        for mode in modes:
            q_emb = encode_texts(model, tok, class_prompts(ds, mode), batch_size=32)
            sims = X_test_e @ q_emb.T  # (N_test, C)
            proba = softmax_np(sims / TEMP)
            m = evaluate(prep.y_test, proba)
            rows.append({
                "dataset": ds, "scheme": scheme, "arm": mode, "budget": "0", "seed": 0,
                "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"],
                "accuracy": m["accuracy"], "recall_at_5fpr": m.get("recall_at_5fpr", np.nan),
            })

        # Encode ONLY the union of train rows used across seeds 0..9 and budgets 8, 16, 64, 256
        needed_idx = sorted({
            int(i)
            for s in SEEDS
            for b in FEWSHOT_BUDGETS
            for i in runner.labelled(prep, b, s)
        })
        idx_map = {orig_i: local_i for local_i, orig_i in enumerate(needed_idx)}
        train_texts = split.train["text"].tolist()
        train_passages = [f"passage: {train_texts[i]}" for i in needed_idx]
        X_train_sub = encode_texts(model, tok, train_passages)

        # Few-shot frozen E5 baselines paired seed-for-seed with WarmDraft
        for b in FEWSHOT_BUDGETS:
            for s in SEEDS:
                tr_orig = runner.labelled(prep, b, s)
                tr_loc = np.array([idx_map[int(i)] for i in tr_orig], dtype=np.int64)
                X_tr = X_train_sub[tr_loc]
                y_tr = prep.y_train[tr_orig]

                # 1. Nearest-centroid cosine prototype (zero hyperparameters)
                proto = np.zeros((n_classes, X_tr.shape[1]), dtype=np.float32)
                seen = np.zeros(n_classes, dtype=bool)
                for c in np.unique(y_tr):
                    v = X_tr[y_tr == c].mean(axis=0)
                    norm = np.linalg.norm(v)
                    if norm > 0:
                        proto[c] = v / norm
                    seen[c] = True
                sims_p = X_test_e @ proto.T
                sims_p[:, ~seen] = -1e9
                proba_p = softmax_np(sims_p / TEMP)
                mp = evaluate(prep.y_test, proba_p)
                rows.append({
                    "dataset": ds, "scheme": scheme, "arm": "e5_proto", "budget": str(b), "seed": s,
                    "macro_f1": mp["macro_f1"], "pr_auc": mp["pr_auc"],
                    "accuracy": mp["accuracy"], "recall_at_5fpr": mp.get("recall_at_5fpr", np.nan),
                })

                # 2. L2-regularized linear probe (C=10.0 on unit-norm embeddings)
                clf = LogisticRegression(C=10.0, max_iter=3000)
                clf.fit(X_tr, y_tr)
                proba_lr = np.zeros((len(prep.y_test), n_classes), dtype=np.float64)
                proba_lr[:, clf.classes_] = clf.predict_proba(X_test_e)
                mlr = evaluate(prep.y_test, proba_lr)
                rows.append({
                    "dataset": ds, "scheme": scheme, "arm": "e5_lr_c10", "budget": str(b), "seed": s,
                    "macro_f1": mlr["macro_f1"], "pr_auc": mlr["pr_auc"],
                    "accuracy": mlr["accuracy"], "recall_at_5fpr": mlr.get("recall_at_5fpr", np.nan),
                })

        # Print summary for panel
        df_p = pd.DataFrame([r for r in rows if r["dataset"] == ds and r["scheme"] == scheme])
        z_str = " | ".join(
            f"{m}={df_p[df_p.arm == m].macro_f1.mean():.3f}" for m in modes
        )
        p16 = df_p[(df_p.arm == "e5_lr_c10") & (df_p.budget == "16")].macro_f1.mean()
        p64 = df_p[(df_p.arm == "e5_lr_c10") & (df_p.budget == "64")].macro_f1.mean()
        print(f"[T21] {ds}/{scheme} ({time.time() - t0:.1f}s): {z_str} | lr@16={p16:.3f} lr@64={p64:.3f}", flush=True)

    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"[T21] Wrote {out_path} ({len(rows)} rows) in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
