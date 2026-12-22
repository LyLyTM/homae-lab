# homae-lab — autoencoder thuần nhất bảo toàn độ lớn

Mô phỏng chính xác quy mô nhỏ cơ chế của **Homogeneous Autoencoders:
Magnitude-Preserving Representation Learning**
([arXiv:2612.34479](https://arxiv.org/abs/2612.34479), nộp 21/12/2026).
Chỉ đọc abstract nên đây là **tái dựng tường minh**, không phải tái lập
bài báo: encoder/decoder thuần nhất dương bảo toàn độ lớn quy định
chính xác, chỉ số đuôi xuyên tâm không đổi, và thuần nhất trên ngưỡng là
điều kiện cần và đủ để bảo toàn độc lập độ lớn–hướng. Mọi số đều là
`Fraction` chính xác (trừ bảng lặp encode–decode dùng float vì mẫu số
phình), thư viện chuẩn thuần.

## Mô hình

- Không gian ambient `R^3` góc phần tư dương, độ lớn quy định
  `r = ||x||_1`, hướng `theta = x/r` trên simplex. Một map *bảo toàn độ
  lớn* nếu `||E(x)||_1 = ||x||_1` mọi `x`; *thuần nhất dương* nếu
  `E(c x) = c E(x)` mọi `c > 0`.
- Sáu encoder `R^3 -> R^2`: `hae` (mạng ReLU không bias, chuẩn hoá lại
  đúng độ lớn đầu vào), `bias` (cùng trọng số cộng bias, không chuẩn
  hoá), `sigmoid` (phi tuyến bão hoà hữu tỉ `v/(1+|v|)` thay sigmoid),
  `pca` (chiếu tuyến tính hai toạ độ đầu), `swap` (bảo toàn độ lớn
  nhưng hoán đổi toạ độ latent khi `r > 4`), `thr_hae` (hoán đổi khi
  `r <= 4`, thuần nhất phía trên ngưỡng).
- Mặt cong dữ liệu: hướng `theta(t) ~ (1, t, t^2)`, `t in [1/4, 4]`.
  Knot-AE thuần nhất mã hoá `u = (x2 + 2 x3)/(2r)` (phiếm hàm bậc 0,
  đơn điệu theo `t`), giải mã nội suy tuyến tính từng đoạn hướng theo
  các knot `u` rồi co giãn đúng độ lớn latent. Biến thể `bias` dịch `u`
  một lượng `~b/(r+b)`; biến thể `saturate` kéo `u` về `1/2` khi `r`
  lớn. Cả ba cùng bảo toàn độ lớn latent — khác nhau chỉ ở hướng.
- Đuôi xuyên tâm: luật Pareto rời rạc `r = 2^k`, `alpha = 1`, xác suất
  `Fraction` chính xác; độc lập độ lớn–hướng đo bằng TV giữa phân phối
  chung latent và tích biên, cộng TV phân phối hướng điều kiện theo `r`
  (bin hướng 1/8).

## Phát hiện chính (benchmark 8 bảng, <1 giây)

- **HAE đúng tuyệt đối, các baseline sai theo hai hướng đối ngược.**
  Lỗi thuần nhất của `hae` bằng 0 và tỉ số độ lớn bằng 1 chính xác mọi
  hướng/mọi `r` từ 1/100 đến 100. `bias` lỗi thuần nhất tối đa 6,75, tỉ
  số độ lớn 2,00–75,75 (bias nuốt tín hiệu nhỏ); `sigmoid` lỗi 1,657,
  tỉ số 0,0124–3,1755 (bão hoà nuốt tín hiệu lớn); `pca` thuần nhất
  chính xác nhưng tỉ số chỉ 0,50–0,75 phụ thuộc hướng; `swap`/`thr_hae`
  tỉ số đúng 1 nhưng lỗi thuần nhất 1,111 khi cắt ngưỡng.
- **Lỗi tái cấu trúc mặt cong: HAE phẳng, bias và saturate là ảnh gương.**
  5 knots: HAE lỗi tương đối trung bình 0,0085 không đổi từ `r = 0,01`
  đến `r = 1000`. Bias tệ nhất ở độ lớn nhỏ (0,5256 tại `r = 0,01`) và
  tiệm cận HAE ở độ lớn lớn (0,0086 tại `r = 1000` — mạng ReLU có bias
  thuần nhất tiệm cận). Saturate ngược lại: 0,0095 tại `r = 0,01` nhưng
  0,5172 tại `r = 1000`. Thêm tham số không cứu được sàn lỗi cấu trúc:
  knots 2→17 đưa HAE 0,1477→0,0003, trong khi bias tại `r = 1` đứng
  ~0,195 và saturate tại `r = 100` đứng ~0,51 bất kể số knots.
- **Chỉ số đuôi: bảo toàn độ lớn giữ nguyên, thuần nhất tiệm cận chỉ dịch
  thang, bão hoà giết đuôi.** Pareto `alpha = 1`, hướng cố định: HAE
  `P(latent > 64)/P(R > 64) = 1` và `alpha` ước lượng đúng 1,000;
  bias tỉ số 4,000 nhưng `alpha` vẫn 1,000 (phình độ lớn một hệ số
  hằng); PCA tỉ số 0,500, `alpha` 1,000 (co một hệ số hằng); sigmoid tỉ
  số 0 — latent bị chặn nên không exceedance nào qua được 64. Nhưng khi
  hướng cực trị trôi không chặn về hướng yếu của PCA (`t ~ sqrt(r)`),
  PCA `alpha` ước lượng thành 2,000 và tỉ số exceedance còn 0,062,
  trong khi HAE vẫn đúng 1,000/1,000: hệ số co phụ thuộc hướng chỉ vô
  hại khi hướng độc lập với độ lớn.
- **Độc lập độ lớn–hướng cần cả hai tính chất, thiếu một là vỡ.** Đầu
  vào độc lập theo cấu trúc: TV chung latent của HAE bằng 0 chính xác;
  bias 0,949, sigmoid 0,972, PCA 0,870, swap/thr_hae 0,500. Hai phản ví
  dụ tách bạch hai điều kiện của abstract: `swap` bảo toàn độ lớn
  nhưng không thuần nhất phía trên ngưỡng → vỡ; `pca` thuần nhất nhưng
  không bảo toàn độ lớn → TV hướng theo `r` bằng 0 (hướng vẫn độc lập)
  nhưng TV chung 0,870 vì độ lớn latent `r·s(theta)` trói độ lớn vào
  hướng. `thr_hae` thuần nhất phía trên ngưỡng: TV điều kiện mỗi phía
  ngưỡng đều 0, gộp qua ngưỡng mới vỡ (0,500) — dạng hữu hạn của "thuần
  nhất trên ngưỡng là cần và đủ". (TV trên support rời rạc bị thổi
  phồng bởi nguyên tử phân biệt; tương phản 0 so với >0 mới là nội
  dung.)
- **Sinh exceedance thất bại ở hướng, không phải độ lớn.** Học hướng ở
  `r = 2`, sinh ở `R = 200` (9 knots): lỗi hướng L1 trung bình HAE
  0,0012, bias 0,1188 (gấp ~99 lần), saturate 0,2751 (gấp ~229 lần),
  trong khi độ lớn sinh đều đúng 200 chính xác nhờ decoder thuần nhất.
  Ngoại suy cực trị bằng latent học ở độ lớn vừa chỉ đúng khi hướng
  latent không phụ thuộc độ lớn lúc học.
- **"Độ lớn quy định" là một lựa chọn, không phải mặc định.** HAE bảo
  toàn L1 chính xác nhưng tỉ số L2 là 1,158–1,321 và tỉ số max-norm
  1,077–1,556 tuỳ hướng: bảo toàn một độ lớn làm méo các độ lớn khác
  một cách phụ thuộc hướng, nên chọn sai độ lớn quy định cho bài toán
  cực trị là tự đưa nhiễu hướng vào đuôi.
- **Lặp encode–decode: chỉ HAE giữ nguyên độ lớn.** 30 vòng lặp từ
  `r0 = 0,01` đến `10000`: HAE kết thúc đúng `r0`; cặp bias sụp về
  cùng một độ lớn 1,0139 bất kể điểm đầu (gain vòng <1; gain >1 thì nổ
  — không có chế độ nào bất biến); sigmoid + decoder HAE sụp về 0,8824.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 test
python3 -m benchmarks.bench             # 8 bảng
```

## Giới hạn

Chỉ đọc abstract, chưa đọc toàn văn: kiến trúc HAE thật, điều kiện tồn
tại nhúng thuần nhất và cận chiều latent đủ của bài báo chưa được đối
chiếu. Mô hình ở đây tự dựng: góc phần tư dương, độ lớn L1, softclip
thay sigmoid, knot-AE viết tay thay vì huấn luyện, mặt cong một tham số.
Số liệu ERA5/mặt cong tổng hợp của tác giả chưa tái lập.

## English summary

Exact-rational toy model of homogeneous autoencoders (arXiv:2612.34479,
abstract only). A bias-free ReLU encoder renormalised to the input L1
magnitude is positively homogeneous and magnitude-preserving exactly;
bias, saturating, PCA, and magnitude-preserving-but-non-homogeneous
encoders each break a different guarantee. Reconstruction error on a
curved surface is scale-invariant for the HAE (0.0085 from r=0.01 to
1000) while bias fails at small magnitude and saturation at large; the
radial tail index is preserved exactly, shifted in scale by
asymptotically homogeneous maps, and destroyed by saturation or by
direction-dependent shrinkage under drifting extremes; magnitude–
direction independence holds iff both homogeneity (above threshold)
and magnitude preservation hold, with explicit counterexamples for
each condition alone.
