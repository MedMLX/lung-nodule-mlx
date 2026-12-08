; Formal SMT-LIB2 invariants for lung-nodule-mlx.
; Every (check-sat) asserts the negation of an invariant and must return unsat.

(set-logic QF_LIA)

; 1. Divisible ceiling padding in predict_maps for DIVISIBLE = (16, 16, 8).
(push)
(declare-const n Int)
(assert (>= n 1))
(define-fun div16 () Int (* (div (+ n 15) 16) 16))
(define-fun div8 () Int (* (div (+ n 7) 8) 8))
(assert (not (and
  (>= div16 n) (< div16 (+ n 16)) (= (mod div16 16) 0) (>= div16 16)
  (>= div8 n) (< div8 (+ n 8)) (= (mod div8 8) 0) (>= div8 8)
)))
(check-sat)
(pop)

; 2. Sliding-window unpad crop exactness and bounds across FPN strides s in {2, 4, 8, 16}.
;    For d = k * s (k >= 1), r = m_r * s (m_r >= 1), n = max(d, r), o = n div s,
;    before = (n - d) div 2, start = before div s, extent = d div s:
;    - start >= 0, extent = k >= 1, start + extent <= o (never empty, never oversized)
;    - n = o * s and d = extent * s (exact stride match for anchors())
;    - when (o - k) is even, before is stride-aligned and start + extent = (before + d) div s.
(push)
(declare-const k Int)
(declare-const m_r Int)
(assert (>= k 1))
(assert (>= m_r 1))

; Stride s = 2
(define-fun d2 () Int (* k 2))
(define-fun r2 () Int (* m_r 2))
(define-fun n2 () Int (ite (>= d2 r2) d2 r2))
(define-fun o2 () Int (div n2 2))
(define-fun b2 () Int (div (- n2 d2) 2))
(define-fun s2 () Int (div b2 2))
(define-fun e2 () Int (div d2 2))

; Stride s = 4
(define-fun d4 () Int (* k 4))
(define-fun r4 () Int (* m_r 4))
(define-fun n4 () Int (ite (>= d4 r4) d4 r4))
(define-fun o4 () Int (div n4 4))
(define-fun b4 () Int (div (- n4 d4) 2))
(define-fun s4 () Int (div b4 4))
(define-fun e4 () Int (div d4 4))

; Stride s = 8
(define-fun d8 () Int (* k 8))
(define-fun r8 () Int (* m_r 8))
(define-fun n8 () Int (ite (>= d8 r8) d8 r8))
(define-fun o8 () Int (div n8 8))
(define-fun b8 () Int (div (- n8 d8) 2))
(define-fun s8 () Int (div b8 8))
(define-fun e8 () Int (div d8 8))

; Stride s = 16
(define-fun d16 () Int (* k 16))
(define-fun r16 () Int (* m_r 16))
(define-fun n16 () Int (ite (>= d16 r16) d16 r16))
(define-fun o16 () Int (div n16 16))
(define-fun b16 () Int (div (- n16 d16) 2))
(define-fun s16 () Int (div b16 16))
(define-fun e16 () Int (div d16 16))

(assert (not (and
  (>= s2 0) (= e2 k) (<= (+ s2 e2) o2) (= n2 (* o2 2)) (= d2 (* e2 2))
  (=> (= (mod (- o2 k) 2) 0) (and (= (mod b2 2) 0) (= (+ s2 e2) (div (+ b2 d2) 2))))

  (>= s4 0) (= e4 k) (<= (+ s4 e4) o4) (= n4 (* o4 4)) (= d4 (* e4 4))
  (=> (= (mod (- o4 k) 2) 0) (and (= (mod b4 4) 0) (= (+ s4 e4) (div (+ b4 d4) 4))))

  (>= s8 0) (= e8 k) (<= (+ s8 e8) o8) (= n8 (* o8 8)) (= d8 (* e8 8))
  (=> (= (mod (- o8 k) 2) 0) (and (= (mod b8 8) 0) (= (+ s8 e8) (div (+ b8 d8) 8))))

  (>= s16 0) (= e16 k) (<= (+ s16 e16) o16) (= n16 (* o16 16)) (= d16 (* e16 16))
  (=> (= (mod (- o16 k) 2) 0) (and (= (mod b16 16) 0) (= (+ s16 e16) (div (+ b16 d16) 16))))
)))
(check-sat)
(pop)

; 3. ResNet50 FPN stride hierarchy and anchor grid divisibility.
;    Given divisible spatial extents d_x = 16*kx, d_y = 16*ky, d_z = 8*kz (kx, ky, kz >= 1):
;    stem (conv1 stride (2,2,1) + maxpool stride (2,2,2)) -> level 0 stride (4,4,2),
;    layer2.0 stride (2,2,2) -> level 1 stride (8,8,4),
;    pyramid subsample ::2 -> level 2 stride (16,16,8).
(push)
(declare-const kx Int)
(declare-const ky Int)
(declare-const kz Int)
(assert (>= kx 1))
(assert (>= ky 1))
(assert (>= kz 1))
(define-fun dx () Int (* 16 kx))
(define-fun dy () Int (* 16 ky))
(define-fun dz () Int (* 8 kz))
(define-fun c1x () Int (+ (div (- (+ dx 6) 7) 2) 1))
(define-fun c1y () Int (+ (div (- (+ dy 6) 7) 2) 1))
(define-fun c1z () Int (+ (div (- (+ dz 6) 7) 1) 1))
(define-fun l0x () Int (+ (div (- c1x 1) 2) 1))
(define-fun l0y () Int (+ (div (- c1y 1) 2) 1))
(define-fun l0z () Int (+ (div (- c1z 1) 2) 1))
(define-fun l1x () Int (+ (div (- (+ l0x 2) 3) 2) 1))
(define-fun l1y () Int (+ (div (- (+ l0y 2) 3) 2) 1))
(define-fun l1z () Int (+ (div (- (+ l0z 2) 3) 2) 1))
(define-fun l2x () Int (+ (div (- l1x 1) 2) 1))
(define-fun l2y () Int (+ (div (- l1y 1) 2) 1))
(define-fun l2z () Int (+ (div (- l1z 1) 2) 1))
(assert (not (and
  (= l0x (* 4 kx)) (= l0y (* 4 ky)) (= l0z (* 4 kz))
  (= l1x (* 2 kx)) (= l1y (* 2 ky)) (= l1z (* 2 kz))
  (= l2x kx) (= l2y ky) (= l2z kz)
  (= dx (* 4 l0x)) (= dy (* 4 l0y)) (= dz (* 2 l0z))
  (= dx (* 8 l1x)) (= dy (* 8 l1y)) (= dz (* 4 l1z))
  (= dx (* 16 l2x)) (= dy (* 16 l2y)) (= dz (* 8 l2z))
)))
(check-sat)
(pop)

; 4. Sliding-window step advancement covers [0, n) with no gaps and valid end clamp.
(push)
(declare-const n Int)
(declare-const r Int)
(declare-const step Int)
(declare-const raw_i Int)
(assert (>= r 1))
(assert (>= n r))
(assert (>= step 1))
(assert (<= step r))
(assert (>= raw_i 0))
(define-fun s_i () Int (ite (<= raw_i (- n r)) raw_i (- n r)))
(define-fun s_next () Int (ite (<= (+ raw_i step) (- n r)) (+ raw_i step) (- n r)))
(assert (not (and
  (>= s_i 0)
  (<= s_i s_next)
  (<= s_next (- n r))
  (<= (- s_next s_i) r)
)))
(check-sat)
(pop)

(reset)
(set-logic QF_NIA)

; 5. Two-variable stride lemma for factored multi-dimensional indexing:
;    If 0 <= row < rows and 0 <= col < cols, then 0 <= row * cols + col < rows * cols.
;    Applied twice: (y, z) -> in_plane < height * width, then (d, in_plane) -> flat < depth * plane.
(push)
(declare-const rows Int)
(declare-const cols Int)
(declare-const row Int)
(declare-const col Int)
(assert (>= rows 1))
(assert (>= cols 1))
(assert (<= 0 row)) (assert (< row rows))
(assert (<= 0 col)) (assert (< col cols))
(define-fun idx () Int (+ (* row cols) col))
(assert (not (and
  (<= 0 idx)
  (< idx (* rows cols))
)))
(check-sat)
(pop)

(reset)
(set-logic QF_LRA)

; 6. Opposite-corner affine AABB invariants for boxes_to_world.
;    Given transformed opposite corners lower, upper:
;    lo = min(lower, upper), hi = max(lower, upper), center = (lo + hi) / 2, size = hi - lo.
;    Proves non-negative extents, exact corner reconstruction, and endpoint containment.
(push)
(declare-const lx Real)
(declare-const ly Real)
(declare-const lz Real)
(declare-const ux Real)
(declare-const uy Real)
(declare-const uz Real)
(define-fun rmin ((a Real) (b Real)) Real (ite (<= a b) a b))
(define-fun rmax ((a Real) (b Real)) Real (ite (>= a b) a b))
(define-fun lox () Real (rmin lx ux))
(define-fun loy () Real (rmin ly uy))
(define-fun loz () Real (rmin lz uz))
(define-fun hix () Real (rmax lx ux))
(define-fun hiy () Real (rmax ly uy))
(define-fun hiz () Real (rmax lz uz))
(define-fun cx () Real (/ (+ lox hix) 2.0))
(define-fun cy () Real (/ (+ loy hiy) 2.0))
(define-fun cz () Real (/ (+ loz hiz) 2.0))
(define-fun sx () Real (- hix lox))
(define-fun sy () Real (- hiy loy))
(define-fun sz () Real (- hiz loz))
(assert (not (and
  (>= sx 0.0) (>= sy 0.0) (>= sz 0.0)
  (= (- cx (/ sx 2.0)) lox) (= (+ cx (/ sx 2.0)) hix)
  (= (- cy (/ sy 2.0)) loy) (= (+ cy (/ sy 2.0)) hiy)
  (= (- cz (/ sz 2.0)) loz) (= (+ cz (/ sz 2.0)) hiz)
  (<= lox lx) (<= lx hix) (<= lox ux) (<= ux hix)
  (<= loy ly) (<= ly hiy) (<= loy uy) (<= uy hiy)
  (<= loz lz) (<= lz hiz) (<= loz uz) (<= uz hiz)
)))
(check-sat)
(pop)

; 7. Axis-aligned affine (diagonal with arbitrary signs, e.g. RAS -> LPS flip (-1,-1,1))
;    maps every point of the 8-corner voxel box inside the opposite-corner AABB [lo, hi].
(push)
(declare-const x0 Real) (declare-const x1 Real)
(declare-const y0 Real) (declare-const y1 Real)
(declare-const z0 Real) (declare-const z1 Real)
(declare-const x Real) (declare-const y Real) (declare-const z Real)
(declare-const tx Real) (declare-const ty Real) (declare-const tz Real)
(assert (<= x0 x1)) (assert (<= y0 y1)) (assert (<= z0 z1))
(assert (<= x0 x)) (assert (<= x x1))
(assert (<= y0 y)) (assert (<= y y1))
(assert (<= z0 z)) (assert (<= z z1))
; Concrete non-zero scales with mixed signs (including negative flip as in RAS<->LPS).
(define-fun ax ((v Real)) Real (+ (* (- 0.703125) v) tx))
(define-fun ay ((v Real)) Real (+ (* (- 0.703125) v) ty))
(define-fun az ((v Real)) Real (+ (* 1.25 v) tz))
(define-fun rmin ((a Real) (b Real)) Real (ite (<= a b) a b))
(define-fun rmax ((a Real) (b Real)) Real (ite (>= a b) a b))
(define-fun lox () Real (rmin (ax x0) (ax x1)))
(define-fun hix () Real (rmax (ax x0) (ax x1)))
(define-fun loy () Real (rmin (ay y0) (ay y1)))
(define-fun hiy () Real (rmax (ay y0) (ay y1)))
(define-fun loz () Real (rmin (az z0) (az z1)))
(define-fun hiz () Real (rmax (az z0) (az z1)))
(assert (not (and
  (<= lox (ax x)) (<= (ax x) hix)
  (<= loy (ay y)) (<= (ay y) hiy)
  (<= loz (az z)) (<= (az z) hiz)
)))
(check-sat)
(pop)
