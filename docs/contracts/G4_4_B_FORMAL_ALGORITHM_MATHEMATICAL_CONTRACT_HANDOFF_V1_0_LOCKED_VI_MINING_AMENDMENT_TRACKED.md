# G4.4-B — FORMAL ALGORITHM & MATHEMATICAL CONTRACT HANDOFF

**Tên file:** `G4_4_B_FORMAL_ALGORITHM_MATHEMATICAL_CONTRACT_HANDOFF_V1_0_LOCKED_VI.md`
**Ngày:** 2026-11-17
**Ngôn ngữ:** Tiếng Việt; giữ nguyên ký hiệu, field và thuật ngữ kỹ thuật tiếng Anh khi cần.
**Phiên bản:** v1.0
**Gate:** G4.4-B
**Trạng thái:** **CLOSED — FORMAL ALGORITHM & MATHEMATICAL CONTRACT LOCKED**
**Implementation:** NOT STARTED
**Training:** NOT AUTHORIZED
**Final test:** PROHIBITED FOR METHOD DEVELOPMENT
**Next authorized step:** **G4.4-C — Offline Verification Protocol**

**AMENDMENT MINING ĐÃ ĐƯỢC ĐỒNG Ý — 2026-11-21:** **chỉ thay đổi mining ratio của cấu hình B2 chính từ \(\rho=0.25\) thành \(\rho=0.50\); giữ nguyên quy tắc không `min-one`, \(K_{\max}=2\), điều kiện H/U, Z2, uncertainty threshold, image/global caps và \(\lambda=0.50\). Các nội dung thêm/sửa do amendment này được bôi đậm để theo dõi.**

---

## 0. Mục đích handoff

Tài liệu này là nguồn chuyển giao cho bước **G4.4-B** của project SSOD + VLM.

Mục tiêu duy nhất của G4.4-B là khóa:

- B2 chính xác làm gì;
- B3 chính xác làm gì;
- biến và ký hiệu;
- công thức toán học;
- comparator;
- threshold;
- thứ tự xử lý;
- ranking/tie-break;
- fallback;
- edge cases;
- pseudocode;
- invariants dùng làm oracle kiểm tra code sau này.

Tài liệu này **không** khóa:

- phép kiểm chứng offline chi tiết — thuộc **G4.4-C**;
- statistical estimands, CI/tests, multiplicity, GO/HOLD/STOP — thuộc **G4.5**;
- VLM exact model/revision/prompt/renderer/parser — khóa ở pre-G5/G5 theo protocol;
- code implementation — thuộc **G5**;
- Student training — chưa được phép.

### Thứ tự project bắt buộc

```text
G4.4-B
Formal Algorithm & Mathematical Contract
      ↓
G4.4-C
Offline Verification Protocol
      ↓
G4.5
Statistical + GO/NO-GO Protocol
      ↓
G5
Implementation / Feasibility
```

**Không được đổi thứ tự này mà không có amendment và phê duyệt rõ ràng của PI/user.**

---

# 1. Nguồn thẩm quyền

Các nguồn phải được đọc cùng handoff này:

1. `G4_2_B2_TECHNICAL_SPEC_V1_0_CONDITIONAL_VI.md`
2. `G4_2_B2_DECISION_HANDOFF_VI_20261113.md`
3. `G4_3_B3_DECISION_RATIONALE_HANDOFF_V1_1_EXPLAINED_VI.md`
4. `G4_3_B3_IMPLEMENTATION_CONTRACT_V1_1_EXPLAINED_VI.md`
5. Audit G4.4-A trên B1 artifacts/source:
   - B1 run sample `OFF_SSL_R50_B10_S01`
   - `best_ema_teacher.pth`
   - `last_ema_teacher.pth`
   - `checkpoint_index.json`
   - `qpseudo_validation.json`
   - `val_last_teacher_predictions.json`
   - `src/evaluation/qpseudo.py`
   - `src/detectors/empty_pseudo_safe_soft_teacher.py`
   - `src/detectors/s9_11_ablation_regression_filter_soft_teacher.py`
6. MMDetection 3.3.0 upstream behavior đã audit:
   - initial pseudo score filtering sử dụng strict `scores > threshold`;
   - SoftTeacher candidate path giữ `scores` và `reg_uncs` sau initial filtering.

### Quy tắc xung đột

Nếu code, source, file handoff cũ hoặc implementation mới mâu thuẫn với contract này:

> **DESIGN_CONFLICT → HOLD**

Không được tự suy đoán hoặc âm thầm chọn một phiên bản.

---

# 2. Vai trò B0–B3

| Nhóm | Định nghĩa | Vai trò |
|---|---|---|
| B0 | Supervised baseline | Reference baseline; không sinh pseudo-label |
| B1 | Original SoftTeacher SSL | Baseline SSL gốc |
| B2 | B1 + strong non-VLM pseudo-label refinement | Primary non-VLM comparator |
| B3 | B2 + frozen VLM evidence | Experimental VLM-assisted intervention |

B2 **không dùng VLM**.

B3 vẫn giữ Student/EMA Teacher của SoftTeacher. VLM:

- không thay Student;
- không thay Teacher;
- không sinh bounding box mới;
- không fine-tune trong primary design;
- chỉ cung cấp evidence để re-rank U hoặc suppress RCNN classification contribution của một số H candidates.

---

# 3. Candidate contract chung

Với logical unlabeled mini-batch \(t\), mỗi Teacher candidate:

\[
d_i=(\mathbf z_i,c_i,s_i,u_i,\mathrm{id}_i)
\]

Trong đó:

- \(\mathbf z_i\): bounding box;
- \(c_i\): teacher-predicted class, \(c_i\in\{1,\ldots,14\}\);
- \(s_i\): Teacher confidence, \(s_i\in[0,1]\);
- \(u_i\): regression uncertainty, finite/nonnegative khi branch yêu cầu;
- \(\mathrm{id}_i\): stable candidate identity.

## 3.1 Initial candidate pool — LOCKED

\[
C_t=\{i:s_i>0.50\}.
\]

**Comparator:** strict `>`.

Không dùng `>=0.50`.

Đây là amendment được khóa sau source audit MMDetection 3.3.0.

## 3.2 Candidate validity

Candidate trong \(C_t\) phải có:

- finite score;
- valid class ID;
- valid bbox geometry;
- stable image identity;
- stable candidate identity.

## 3.3 Stable candidate ID — LOCKED

Logical identity:

\[
\mathrm{id}_i=
(\mathrm{run\_id},
\mathrm{logical\_batch\_id},
\mathrm{image\_id},
\mathrm{native\_candidate\_index})
\]

`native_candidate_index` phải được gắn trước B2 adaptive filtering.

Không dùng floating-point bbox làm candidate ID.

---

# 4. B2 primary configuration — LOCKED

**Primary B2 = B2-P0.**

| Parameter | B2-P0 |
|---|---:|
| Initial teacher filter | strict \(>0.50\) |
| \(\tau_g\) | 0.90 |
| \(\tau_{\min}\) | 0.70 |
| \(\tau_{\max}\) | 0.90 |
| \(\kappa\) | 30 |
| quantile \(q\) | 0.80 |
| FIFO \(W\) | 256 scores/class |
| \(N_{\min}\) | 32 scores/class |
| \(\rho\) | **0.50** |
| \(K_{\max}\) | 2/class/logical batch |
| \(K_0\) | 1/class/logical batch |
| \(\tau_{E2}\) | 0.85 |
| \(\tau_{unc}\) | 0.02 |
| \(\lambda\) | 0.50 |
| \(C_{image}\) | 1 |
| \(C_{global}\) | 2 |

**Ghi chú amendment mining:** **Audit feasibility trên 8 run S01 cho thấy 2,266 class-batch có \(|H|>0\), trong đó 1,853 có \(|H|=1\), 383 có \(|H|=2\), 30 có \(|H|=3\), và không có trường hợp \(|H|\ge4\). Với \(\rho=0.25\), công thức floor tạo 0 proposal M2 trong toàn bộ các class-batch đã quan sát. Chọn \(\rho=0.50\) để loại bỏ structural no-op này trong khi vẫn giữ quota tỷ lệ theo \(|H|\); không dùng `min-one`. Quyết định này dựa trên khả năng kích hoạt cơ chế, không dựa trên validation mAP hoặc final test.**

**Giới hạn bằng chứng:** **Trong 8 run S01, candidate và H tập trung gần như hoàn toàn ở Aortic enlargement và Cardiomegaly. Artifact hiện có không lưu Teacher predictions trước filter strict `score > 0.50`, nên không kết luận nguyên nhân của sự tập trung theo class. Amendment này không nhằm ép mining phủ đủ 14 class.**

## 4.1 B2 sensitivity configuration

**B2-P1 = sensitivity-only.**

**Các khác biệt so với P0 sau amendment mining:**

\[
\tau_{\min}=0.60,\quad
\kappa=10,\quad
q=0.70,\quad
W=512,\quad
\tau_{E2}=0.80.
\]

**\(\rho=0.50\) vẫn được giữ trong P1 nhưng không còn là khác biệt so với P0, vì P0 sau amendment cũng dùng \(\rho=0.50\).**

Các thông số còn lại giống P0.

**Không được chọn P1 thay P0 vì validation/test thuận lợi hơn.**

---

# 5. B2 formulas — LOCKED

## 5.1 W1 — Support-based shrinkage

Với \(n_{c,b}\) là số labeled training images có ít nhất một GT box class \(c\):

\[
w_{c,b}=\frac{n_{c,b}}{n_{c,b}+\kappa}.
\]

Không dùng box count.

Không diễn giải \(w_{c,b}\) là Teacher precision hoặc probability correctness.

## 5.2 RW1/T1 — Historical quantile

\[
\hat\tau_{c,t}
=
\begin{cases}
Q_q(R_{c,t}),&|R_{c,t}|\ge N_{\min}\\
\tau_g,&|R_{c,t}|<N_{\min}.
\end{cases}
\]

`R_{c,t}` là FIFO score history của class \(c\) **trước batch hiện tại**.

Current batch scores không được dùng để tính threshold của chính current batch.

## 5.3 Quantile interpolation — LOCKED

Với ordered scores:

\[
x_{(0)}\le \cdots\le x_{(N-1)}
\]

đặt:

\[
h=(N-1)q,\qquad
j=\lfloor h\rfloor,\qquad
\gamma=h-j.
\]

Nếu \(j<N-1\):

\[
Q_q=(1-\gamma)x_{(j)}+\gamma x_{(j+1)}.
\]

Dùng **linear interpolation**.

Không phụ thuộc vào library default.

## 5.4 Adaptive threshold

\[
\tau_{c,b,t}
=
\operatorname{clip}\left(
w_{c,b}\hat\tau_{c,t}
+
(1-w_{c,b})\tau_g,
\tau_{\min},
\tau_{\max}
\right).
\]

---

# 6. H/U partition — LOCKED AMENDMENT

Để bảo toàn boundary semantics của B1, khóa:

\[
H_{c,t}
=
\{i\in C_t:c_i=c,\ s_i>\tau_{c,b,t}\}
\]

và:

\[
U_{c,t}
=
\{i\in C_t:c_i=c,\ s_i\le\tau_{c,b,t}\}.
\]

Điều này **thay thế draft cũ `>= / <`**.

Lý do:

- B1 classification filtering dùng strict `>`;
- candidate có score đúng 0.90 không được xem là high khi \(\tau=0.90\).

H và U không giao nhau và phủ toàn bộ candidate pool theo class sau initial filtering.

---

# 7. M2 — LOCKED

Nếu:

\[
|H_{c,t}|>0
\]

thì:

\[
K_{c,t}
=
\min\left(K_{\max},
\left\lfloor\rho |H_{c,t}|\right\rfloor\right).
\]

**Primary sau amendment:**

**\[
K_{c,t}
=
\min\left(2,
\left\lfloor0.50 |H_{c,t}|\right\rfloor\right).
\]**

**Không `min-one`. Nếu floor vẫn cho \(K=0\), chọn 0 candidate; không bật Z2 khi \(H>0\).**

Eligible pool:

\[
E_{c,t}^{M2}=U_{c,t}.
\]

Ranking:

1. score DESC;
2. candidate ID ASC.

Lấy tối đa \(K_{c,t}\).

Nếu floor cho \(K=0\):

> chọn 0 candidate.

Không `min-one`.

Nếu \(H>0\) nhưng \(K=0\):

> **không bật Z2**.

---

# 8. Z2/E2-Z — LOCKED

Chỉ khi:

\[
|H_{c,t}|=0
\]

thì:

\[
E^Z_{c,t}
=
\{i\in U_{c,t}:
s_i\ge\tau_{E2},
u_i\text{ finite},
u_i<\tau_{unc}
\}.
\]

Primary P0:

\[
\tau_{E2}=0.85,\qquad
\tau_{unc}=0.02.
\]

Cap:

\[
K_{c,t}
=
\min(K_0,|E^Z_{c,t}|).
\]

Primary:

\[
K_0=1.
\]

Missing/NaN/Inf uncertainty:

> candidate không eligible.

Không zero-fill.

Không hạ floor để ép candidate vào Z2.

---

# 9. B2 global allocation — LOCKED

Tạo class proposals từ M2 hoặc Z2.

Union tất cả proposed candidates.

Global ranking:

1. score DESC;
2. candidate ID ASC.

Duyệt tuần tự và bắt buộc thỏa đồng thời:

\[
|M_t^{(2)}\cap C_{c,t}|\le K_{c,t}
\]

\[
|M_t^{(2)}\cap C_{x,t}|\le C_{image}
\]

\[
|M_t^{(2)}|\le C_{global}.
\]

Primary:

\[
C_{image}=1,\qquad C_{global}=2.
\]

Tập cuối:

\[
M_t^{(2)}.
\]

Actual class slots:

\[
q_{c,t}
=
|M_t^{(2)}\cap\{c_i=c\}|.
\]

**\(q_{c,t}\) là actual B2 slots sau mọi caps, không phải \(K_{c,t}\).**

---

# 10. RW1 transaction semantics — LOCKED

FIFO được đọc trước current selection.

Sau khi batch selection/training transaction hoàn tất hợp lệ, append current candidate scores theo thứ tự deterministic:

\[
(\mathrm{image\ order},\mathrm{native\ candidate\ index}).
\]

Giữ tối đa \(W\) observations/class.

Nếu:

- optimizer update bị AMP skip;
- batch abort;
- transaction fail;

thì:

> **không commit FIFO update**.

Resume phải phục hồi chính xác:

- FIFO contents;
- FIFO order;
- actual update state;
- RNG/sampler state theo implementation contract.

---

# 11. B2 L2-B classification weighting — LOCKED

Với sampled RoI \(j\):

- \(a_j^{(0)}\): B1 reference classification weight;
- \(m_j=1\): positive RoI assigned to mined U pseudo-box.

Primary:

\[
\lambda=0.50.
\]

Weight:

\[
a_j^{B2}
=
a_j^{(0)}
[(1-m_j)+0.50m_j].
\]

Reference factor:

\[
F_{ref}
=
\frac{N_{RoI}}
{\max(\sum_j a_j^{(0)},1)}.
\]

Loss:

\[
L_{cls}^{B2}
=
F_{ref}
L_{BBoxHead}
(\mathbf p,\mathbf y,\mathbf a^{B2}).
\]

Chỉ positive classification RoIs assigned to mined U pseudo-boxes bị reduced weight.

Không:

- scale toàn bộ unsupervised classification loss;
- sửa sampled negatives;
- thay RPN threshold;
- thay RCNN bbox-regression rule;
- dùng reduced weights để recompute reference denominator.

---

# 12. B3 reference-first contract — LOCKED

B3 bắt buộc tính hoàn chỉnh:

\[
M_t^{(2)}
=
Select_{B2}(C_t,state_t)
\]

trước VLM intervention.

`M_t^(2)` là immutable reference.

B3 không được mutate:

- B2 FIFO history;
- B2 class slot allocation;
- baseline selected IDs;
- baseline cap calculation

trước intervention.

---

# 13. B3 primary review budget — LOCKED

**Primary B3 review budget = V0.**

\[
R_{max}=4,\qquad
R_U=3,\qquad
R_H=1,\qquad
C_{sup}=1.
\]

Sensitivity-only V1:

\[
R_{max}=8,\qquad
R_U=6,\qquad
R_H=2,\qquad
C_{sup}=1.
\]

Không reallocate branch caps:

- U thiếu không làm tăng H cap;
- H thiếu không làm tăng U cap.

Tổng:

\[
r_U\le R_U,\qquad
r_H\le R_H,\qquad
r_U+r_H\le R_{max}.
\]

---

# 14. VLM data contract — LOCKED SEMANTICS

VLM nhận:

1. full CXR;
2. một marked candidate box;
3. class term/glossary tương ứng.

Một candidate/request.

Không conversational carry-over giữa candidates.

VLM **không được nhận**:

- Teacher score;
- Teacher rank;
- B2 selected flag;
- GT;
- validation labels;
- clinical report;
- extra clinical metadata.

Semantic decision:

\[
decision_i\in
\{support,reject,uncertain\}.
\]

Region response:

\[
region_i\in
\{yes,no,uncertain\}.
\]

Actionable evidence yêu cầu:

\[
region_i=yes.
\]

Malformed/timeout/parser failure:

\[
V_i=abstain.
\]

`abstain` = neutral, không phải negative.

Exact model/revision/prompt/renderer/parser chưa khóa tại G4.4-B.

---

# 15. U review allocator — LOCKED

Class \(c\) chỉ eligible cho online U review nếu:

\[
K_{c,t}>0
\]

\[
q_{c,t}>0
\]

\[
G_c^U=PASS.
\]

Nếu một điều kiện không thỏa:

> U intervention OFF cho class đó.

Global U review ranking:

1. Teacher score DESC;
2. candidate ID ASC.

Primary review cap:

\[
R_U=3.
\]

---

# 16. U1 — Within-class VLM re-ranking — LOCKED

Với U candidate được review:

\[
tier(i)=
\begin{cases}
0,&decision=support\land region=yes\\
2,&decision=reject\land region=yes\\
1,&otherwise.
\end{cases}
\]

Chỉ sử dụng tier khi:

\[
G_c^U=PASS.
\]

Within-class ranking:

1. tier ASC;
2. Teacher score DESC;
3. candidate ID ASC.

B3 class selection phải thỏa:

\[
|M^{(3)}_{t,c}|\le q_{c,t}.
\]

Nếu:

\[
q_{c,t}=0
\]

thì:

> **không U recovery cho class đó**.

Không transfer quota giữa classes.

VLM reject:

> hạ rank, không hard-delete.

Nếu replacement gây per-image/global conflict:

1. thử next eligible candidate cùng class;
2. nếu không có alternative hợp lệ → giữ B2 source slot.

Nếu class không có actionable evidence:

\[
M^{(3)}_{t,c}=M^{(2)}_{t,c}.
\]

---

# 17. H review allocator — LOCKED

Với \(i\in H_{c,t}\):

\[
\delta_i=s_i-\tau_{c,b,t}.
\]

Chỉ class có:

\[
G_c^H=PASS
\]

mới eligible cho H intervention.

Sort:

1. \(\delta_i\) ASC;
2. candidate ID ASC.

Primary H review cap:

\[
R_H=1.
\]

H count và B2 K/Z2 eligibility được tính **trước suppression**.

H2 không được làm thay đổi:

- H count;
- \(K_c\);
- Z2 state;
- U quota

trong batch hiện tại.

---

# 18. H2 suppression — LOCKED

\[
Suppress_i
=
\mathbf 1[reviewed_i]
\mathbf 1[valid_i]
\mathbf 1[region_i=yes]
\mathbf 1[decision_i=reject]
\mathbf 1[G^H_{c_i}=PASS]
\mathbf 1[cap\ available].
\]

Primary:

\[
C_{sup}=1
\]

per logical mini-batch.

Nếu cap hết:

> keep B2 behavior.

---

# 19. S1 classification-only suppression — LOCKED

Đặt:

\[
h_j=1
\]

nếu sampled **positive** RoI \(j\) mapped tới H pseudo-GT đã H2 suppress.

B3 weight:

\[
a_j^{B3}
=
a_j^{(0)}
[(1-m_j)+0.50m_j]
(1-h_j).
\]

Loss:

\[
L_{cls}^{B3}
=
F_{ref}
L_{BBoxHead}
(\mathbf p,\mathbf y,\mathbf a^{B3}).
\]

Cùng:

\[
F_{ref}
=
\frac{N_{RoI}}
{\max(\sum_j a_j^{(0)},1)}.
\]

Phải thỏa:

\[
m_jh_j=0.
\]

H2:

- không relabel positive thành background;
- không sửa negative weights;
- không sửa RPN;
- không sửa RCNN bbox regression;
- không xóa pseudo-GT trước sampling chỉ để đạt suppression.

---

# 20. Reliability gate semantics — LOCKED LOGIC, NOT NUMERIC

Hai gate độc lập:

\[
G_c^U\in\{PASS,FAIL,INSUFFICIENT\}
\]

\[
G_c^H\in\{PASS,FAIL,INSUFFICIENT\}.
\]

Không pooled rescue.

Nếu `FAIL` hoặc `INSUFFICIENT`:

> corresponding intervention OFF.

Candidate-level reliability quantities:

\[
\widehat{PPV}^{U}_c
=
\frac{\sum_{i\in S_c}Y_i}{|S_c|}
\]

và:

\[
\widehat{CR}^{H}_c
=
\frac{\sum_{i\in J_c}(1-Y_i)}{|J_c|}.
\]

Nhưng các mục sau **chưa khóa ở G4.4-B**:

- IoU matching threshold;
- minimum images/candidate support;
- lower confidence bound requirements;
- cluster-aware CI/test;
- multiplicity;
- exact PASS cutoff;
- U utility margin;
- H harm tolerance.

Những mục này thuộc **G4.5**.

---

# 21. Edge-case contract — LOCKED

| Trigger | Required behavior |
|---|---|
| FIFO history < \(N_{min}\) | dùng \(\tau_g=0.90\) |
| \(n_{c,b}=0\) | \(w=0\) |
| \(H>0,K=0\) | 0 mined, không Z2 |
| \(H=0\) | chỉ Z2/E2-Z |
| missing/NaN/Inf `reg_unc` trong Z2 | not eligible |
| \(q_c=0\) | không U review/replacement |
| invalid VLM response | abstain/neutral |
| `region != yes` | non-actionable |
| gate FAIL/INSUFFICIENT | intervention OFF, B2 fallback |
| no actionable U evidence | exact B2 class subset |
| H suppress cap exhausted | keep B2 H |
| replacement violates image/global cap | next same-class alternative hoặc revert |
| system-wide VLM failure | `FEASIBILITY_FAIL`, không silent B2 substitution |
| all gates OFF | B3 phải bằng B2 same-state |
| optimizer update skipped/aborted | không commit FIFO |

---

# 22. Reference pseudocode — LOCKED LOGIC

```text
FOR each logical unlabeled mini-batch t:

    # ---------- B2 ----------
    Teacher inference

    C = candidates with score > 0.50
    attach stable candidate IDs
    retain bbox/class/score/reg_unc

    FOR each class c:
        read FIFO R[c] BEFORE current batch

        IF len(R[c]) >= 32:
            qhat = linear_quantile(R[c], 0.80)
        ELSE:
            qhat = 0.90

        w = n[c,b] / (n[c,b] + 30)

        tau[c] = clip(
            w*qhat + (1-w)*0.90,
            0.70,
            0.90
        )

        H[c] = score > tau[c]
        U[c] = score <= tau[c]

        IF len(H[c]) > 0:
            K[c] = min(2, floor(0.50*len(H[c])))
            eligible[c] = U[c]
        ELSE:
            eligible[c] =
                U[c] where
                score >= 0.85
                AND reg_unc finite
                AND reg_unc < 0.02

            K[c] = min(1, len(eligible[c]))

        rank eligible[c]:
            score DESC
            candidate_id ASC

        propose top K[c]

    union class proposals

    global rank:
        score DESC
        candidate_id ASC

    enforce:
        <=1 mined candidate/image
        <=2 mined candidates/logical batch
        <=K[c]/class

    M2 = immutable selected set
    q[c] = actual slots class c in M2

    # ---------- B3 ----------
    read frozen class/action reliability gates

    U review eligibility:
        K[c] > 0
        AND q[c] > 0
        AND G_U[c] == PASS

    rank U review pool:
        score DESC
        candidate_id ASC

    review <=3 U

    H review eligibility:
        G_H[c] == PASS

    rank H:
        (score - tau[c]) ASC
        candidate_id ASC

    review <=1 H
    total VLM requests <=4

    VLM receives:
        full image
        one marked candidate
        class term only

    invalid / region != yes:
        neutral

    M3 = copy(M2)

    FOR each class with U gate PASS:
        rank U:
            support
            neutral
            reject
            then score DESC
            then candidate_id ASC

        replace only within same class slots
        never exceed q[c]
        preserve image/global caps
        unsafe replacement => revert source B2 slot

    H_suppress =
        reviewed H
        AND valid reject
        AND region yes
        AND G_H PASS
        AND suppression cap <=1

    apply B2 lambda=0.50 to mined-positive cls RoIs

    mapped positive cls RoIs from H_suppress:
        weight = 0

    never relabel as background
    never alter negatives
    never alter RPN/bbox-regression policy

    IF optimizer update commits:
        append current C scores to FIFO
    ELSE:
        rollback FIFO transaction
```

**Dòng pseudocode được amendment:** **`K[c] = min(2, floor(0.50*len(H[c])))`. Không thay đổi ranking, eligible pool, fallback Z2, class/image/global caps hoặc classification weight.**

---

# 23. Definition of Code Correctness — LOCKED

Implementation chỉ được gọi là đúng contract nếu các invariants sau PASS:

1. Same Teacher/FIFO/input → same B2 \(M^{(2)}\).
2. Current batch không ảnh hưởng threshold của chính batch đó.
3. All-gates-OFF: B3 = B2 selected IDs/weights/loss trong tolerance.
4. B2 reference immutable trước intervention.
5. Không cross-class slot theft.
6. \(q_c=0\Rightarrow\) no U recovery.
7. \(H>0,K=0\Rightarrow\) no Z2.
8. Class/image/global caps đồng thời đúng.
9. VLM payload không chứa score/rank/GT/B2-selection flag.
10. Invalid VLM output → neutral.
11. H2 chỉ tác động positive RCNN classification RoIs.
12. H2 không mutate sampled negatives.
13. RPN/RCNN bbox-regression parity với baseline contract.
14. \(F_{ref}\) tính từ pre-L2/S1 reference weights.
15. \(m_jh_j=0\).
16. Resume khôi phục FIFO contents/order/state.
17. AMP skipped update không commit FIFO.
18. Không final-test leakage.
19. Không hidden unlabeled-training GT leakage.
20. Technically valid NO-OP B3 không được loại khỏi analysis.

Bất kỳ invariant bắt buộc nào FAIL:

> implementation FAIL / HOLD.

Không được “sửa methodology cho khớp code” sau khi thấy outcome.

---

# 24. Những gì cố ý để lại cho bước sau

## G4.4-C — NEXT AUTHORIZED STEP

Chỉ khóa:

> **Cách kiểm chứng B2 vs B3 offline trên cùng fixed candidate pool.**

G4.4-C phải xác định:

- candidate snapshot/population nào;
- B2/B3 fixed-candidate comparison;
- VLM image/region reliance controls;
- sham/negative controls;
- U-only / H-only / U+H decomposition;
- matched burden;
- outputs/logs cần lưu;
- feasibility evidence nào đủ để sang G4.5.

Không khóa statistical PASS cutoffs ở G4.4-C nếu đã giao cho G4.5.

## G4.5 — SAU G4.4-C

Khóa:

- IoU matching;
- development vs gate-confirmation split;
- min support;
- cluster-aware uncertainty;
- CI/tests;
- multiplicity;
- reliability numerical gates;
- GO/HOLD/STOP;
- downstream estimands;
- missingness/failure policy;
- model/prompt selection policy;
- test/publication firewall.

## G5 — SAU G4.5

Mới được:

- viết code;
- tải/chạy VLM theo exact frozen version;
- tạo candidate exporter;
- unit/integration tests;
- runtime parity;
- offline feasibility execution.

Student training vẫn cần authorization riêng.

---

# 25. Scientific non-claims

G4.4-B **không chứng minh**:

- B2 tốt hơn B1;
- B3 tốt hơn B2;
- VLM có reliability đủ dùng;
- VLM cải thiện downstream Student;
- pseudo-label noise là nguyên nhân duy nhất của SSL cũ kém SUP;
- P0/V0 là globally optimal;
**- amendment \(\rho=0.50\) không chứng minh mining cải thiện mAP, không chứng minh mining hoạt động đồng đều trên 14 class, và không giải thích nguyên nhân Teacher candidate concentration theo class;**
- B3−B2 là pure causal VLM effect trong mọi nghĩa.

G4.4-B chỉ khóa **phương pháp được dự định triển khai**.

---

# 26. Final state

**G4.4-A:** CLOSED — GO WITH DOCUMENTED LIMITATION
**G4.4-B:** **CLOSED — FORMAL ALGORITHM & MATHEMATICAL CONTRACT LOCKED**
**G4.4-C:** NOT STARTED
**G4.5:** NOT STARTED
**G5:** NOT AUTHORIZED / NOT STARTED

### Primary locked identities

**B2 primary**

> `B2-P0`

**B2 sensitivity**

> `B2-P1`

**B3 primary**

> `B2-P0 + V0 frozen-VLM U1/H2 intervention`

**B3 sensitivity review capacity**

> `V1`

### Next authorized step

> **G4.4-C — Offline Verification Protocol**

Không chuyển sang G4.5 hoặc G5 trước khi G4.4-C hoàn tất và được phê duyệt.

---

## 27. One-paragraph handoff prompt

> Tiếp tục project SSOD+VLM từ `G4_4_B_FORMAL_ALGORITHM_MATHEMATICAL_CONTRACT_HANDOFF_V1_0_LOCKED_VI.md`. G4.4-A đã CLOSED: GO WITH DOCUMENTED LIMITATION; G4.4-B đã CLOSED và khóa formal algorithm/mathematical contract. B2 primary = B2-P0; B2 sensitivity = P1; initial candidate filter strict score >0.50; adaptive H/U partition strict H: score>tau và U: score<=tau; **mining amendment đã được đồng ý: B2 primary dùng \(\rho=0.50\), \(K_{\max}=2\), không `min-one`; giữ nguyên Z2, uncertainty threshold, image/global caps và \(\lambda=0.50\)**; B2 dùng W1/T1/RW1 + M2/Z2/E2-Z + L2-B; B3 primary = B2-P0 + V0 frozen-VLM U1 within-class re-ranking + H2 classification-only suppression; review caps V0=4/3/1, suppression cap=1; no cross-class quota theft; q_c=0 => no U recovery; all-gates-OFF => B3 must equal B2 same-state. Không code/training/test. Bước duy nhất tiếp theo là G4.4-C — Offline Verification Protocol; sau đó mới G4.5; sau G4.5 mới G5. Không đổi thứ tự nếu chưa có amendment được phê duyệt.
