# TÀI LIỆU LÝ THUYẾT DEEP LEARNING & THUẬT TOÁN GRU (FROM SCRATCH)

**Học phần:** IT4930 - Nhập môn Khoa học Dữ liệu (IT4930-KHDL)  
**Đơn vị:** Viện Công nghệ Thông tin và Truyền thông - Đại học Bách khoa Hà Nội (HUST)  
**Đề tài:** Dự báo lưu lượng giao thông liên bang I-94 (*Metro Interstate Traffic Volume Forecasting*)  
**Phạm vi tài liệu:** Xây dựng nền tảng lý thuyết Deep Learning từ con số 0 đến đặc tả toán học đầy đủ cho thuật toán **MLP (Baseline)** và **GRU (Chủ lực)** cài đặt hoàn toàn bằng **NumPy** (không dùng PyTorch/TensorFlow/Keras).  

---

## MỤC LỤC
1. [Phần I: Nền tảng Deep Learning](#phần-i-nền-tảng-deep-learning)
   - [1.1. Nơ-ron nhân tạo thực chất là gì?](#11-nơ-ron-nhân-tạo-thực-chất-là-gì)
   - [1.2. Tại sao cần Hàm kích hoạt (Activation Function)?](#12-tại-sao-cần-hàm-kích-hoạt-activation-function)
   - [1.3. Từ 1 Nơ-ron đến Mạng Nơ-ron Sâu (MLP)](#13-từ-1-nơ-ron-đến-mạng-nơ-ron-sâu-mlp)
2. [Phần II: Cơ chế Mạng Nơ-ron "Tự Học" (Forward, Loss, Backprop, Optimizer)](#phần-ii-cơ-chế-mạng-nơ-ron-tự-học)
   - [2.1. Vòng lặp học tập 4 bước kinh điển](#21-vòng-lặp-học-tập-4-bước-kinh-điển)
   - [2.2. Trực giác về Đạo hàm & Lan truyền ngược (Backpropagation)](#22-trực-giác-về-đạo-hàm--lan-truyền-ngược-backpropagation)
   - [2.3. Tối ưu hóa bằng Gradient Descent và Adam Optimizer](#23-tối-ưu-hóa-bằng-gradient-descent-và-adam-optimizer)
3. [Phần III: Từ MLP đến Chuỗi thời gian — RNN và sự ra đời của GRU](#phần-iii-từ-mlp-đến-chuỗi-thời-gian--rnn-và-sự-ra-đời-của-gru)
   - [3.1. Điểm yếu "mất trí nhớ" của MLP trên dữ liệu giao thông](#31-điểm-yếu-mất-trí-nhớ-của-mlp-trên-dữ-liệu-giao-thông)
   - [3.2. Mạng Hồi quy (RNN) và "Tờ giấy nháp trí nhớ"](#32-mạng-hồi-quy-rnn-và-tờ-giấy-nháp-trí-nhớ)
   - [3.3. Nỗi đau Vanishing Gradient & Tại sao GRU giải quyết triệt để](#33-nỗi-đau-vanishing-gradient--tại-sao-gru-giải-quyết-triệt-để)
4. [Phần IV: Đặc tả Toán học Đầy đủ của GRU (Chuẩn Ma trận NumPy)](#phần-iv-đặc-tả-toán-học-đầy-đủ-của-gru-chuẩn-ma-trận-numpy)
   - [4.1. Quy ước kích thước Tensor (Row-Major)](#41-quy-ước-kích-thước-tensor-row-major)
   - [4.2. Lan truyền thẳng (Forward Pass) tại bước thời gian t](#42-lan-truyền-thẳng-forward-pass-tại-bước-thời-gian-t)
   - [4.3. Tầng Đầu ra (MLP Head) & Hàm Mất mát (Huber Loss)](#43-tầng-đầu-ra-mlp-head--hàm-mất-mát-huber-loss)
   - [4.4. Lan truyền Ngược theo Thời gian (BPTT)](#44-lan-truyền-ngược-theo-thời-gian-bptt)
5. [Phần V: Kỹ thuật Ổn định Huấn luyện & Đặc thù Dữ liệu I-94](#phần-v-kỹ-thuật-ổn-định-huấn-luyện--đặc-thù-dữ-liệu-i-94)
   - [5.1. Cắt gọt Gradient (Global Gradient Norm Clipping)](#51-cắt-gọt-gradient-global-gradient-norm-clipping)
   - [5.2. Kiểm chứng Đạo hàm số (Numerical Gradient Checking)](#52-kiểm-chứng-đạo-hàm-số-numerical-gradient-checking)
   - [5.3. Chuẩn hóa dữ liệu (Scaling) & Xử lý đứt quãng thời gian (Time Gaps)](#53-chuẩn-hóa-dữ-liệu-scaling--xử-lý-đứt-quãng-thời-gian-time-gaps)
6. [Phần VI: Thiết kế Kiến trúc Code From Scratch bằng NumPy](#phần-vi-thiết-kế-kiến-trúc-code-from-scratch-bằng-numpy)

---

## Phần I: Nền tảng Deep Learning

### 1.1. Nơ-ron nhân tạo thực chất là gì?

Hãy tưởng tượng bạn cần dự đoán số lượng xe (`traffic_volume`) đi qua cao tốc I-94 dựa vào các thông số đầu vào như Giờ trong ngày ($x_1$), Nhiệt độ ($x_2$), Ngày lễ ($x_3$).

Một **Nơ-ron nhân tạo (Artificial Neuron)** — viên gạch cơ bản nhất của Deep Learning — chỉ thực hiện một phép tổ hợp tuyến tính đơn giản:

$$z = w_1 x_1 + w_2 x_2 + \dots + w_D x_D + b = \sum_{j=1}^{D} w_j x_j + b$$

Trong đó:
* $x_j$: Giá trị đặc trưng đầu vào (*Input features*).
* $w_j$: **Trọng số (Weight)** — biểu thị mức độ quan trọng của thông tin $x_j$. Thông tin nào ảnh hưởng mạnh tới lưu lượng xe sẽ có $|w_j|$ lớn; thông tin nào không liên quan sẽ có $w_j \approx 0$.
* $b$: **Độ lệch (Bias)** — mức nền mặc định khi tất cả đầu vào bằng 0.

---

### 1.2. Tại sao cần Hàm kích hoạt (Activation Function)?

Nếu chỉ cộng nhân như trên, phương trình $z = w_1 x_1 + w_2 x_2 + b$ chỉ biểu diễn được **một đường thẳng (hoặc mặt phẳng)**. Dù bạn có ghép 100 tầng nơ-ron kiểu đó nối tiếp nhau, tổng hợp của nhiều phép tính tuyến tính vẫn chỉ là... **một đường thẳng**!

Trong khi đó, kết quả EDA của tập dữ liệu I-94 đã chứng minh:
* Lưu lượng giao thông biến thiên **phi tuyến tính** rất mạnh (đêm khuya $489$ xe/h $\rightarrow$ sáng $6,158$ xe/h $\rightarrow$ trưa hạ xuống $4,915$ xe/h $\rightarrow$ chiều vọt lên $6,288$ xe/h $\rightarrow$ khuya tụt đáy).
* Phân phối `traffic_volume` có tới **3 đỉnh cực đại (Trimodal Distribution)**.

Để mạng nơ-ron bẻ cong được đường thẳng và học được quy luật phức tạp, đầu ra $z$ bắt buộc phải đi qua một hàm phi tuyến gọi là **Hàm kích hoạt (Activation Function)**: $a = f(z)$.

#### 3 Hàm kích hoạt cốt lõi dùng trong dự án:

| Hàm kích hoạt | Công thức toán học | Khoảng giá trị đầu ra | Đạo hàm | Vai trò trong dự án |
| :--- | :---: | :---: | :---: | :--- |
| **ReLU** | $\text{ReLU}(z) = \max(0, z)$ | $[0, +\infty)$ | $1$ nếu $z > 0$, ngược lại $0$ | Dùng ở tầng ẩn MLP & Prediction Head; tính cực nhanh, hạn chế tắt gradient cho số dương. |
| **Sigmoid ($\sigma$)** | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | $(0, 1)$ | $\sigma(z)(1 - \sigma(z))$ | Đóng vai trò **"Cái Van khóa nước"** từ 0% đến 100% trong 2 cổng của GRU ($z_t$ và $r_t$). |
| **Tanh** | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, +1)$ | $1 - \tanh^2(z)$ | Chuẩn hóa tín hiệu ứng viên trạng thái ẩn trong GRU về vùng đối xứng quanh 0. |

---

### 1.3. Từ 1 Nơ-ron đến Mạng Nơ-ron Sâu (MLP)

**MLP (Multi-Layer Perceptron)** được tạo thành bằng cách xếp nhiều tầng nơ-ron nối tiếp nhau:

```mermaid
flowchart LR
    I["Input Layer (x)<br/>Gio, Thoi tiet, Ngay le"] --> H1["Hidden Layer 1<br/>Linear + ReLU"]
    H1 --> H2["Hidden Layer 2<br/>Linear + ReLU"]
    H2 --> O["Output Layer<br/>Du bao luu luong xe"]
```

* **Tầng ẩn đầu tiên:** Học các mẫu đơn giản (ví dụ: nhận diện trời đang lạnh dưới $0^\circ\text{C}$, hay đang là khung giờ sáng).
* **Tầng ẩn sâu hơn:** Kết hợp các mẫu đơn giản thành khái niệm cấp cao (ví dụ: *"7h sáng + Ngày thường + Không mưa $\rightarrow$ Giờ cao điểm đi làm cực đại"*).

---

## Phần II: Cơ chế Mạng Nơ-ron "Tự Học"

### 2.1. Vòng lặp học tập 4 bước kinh điển

Khi mới khởi tạo, toàn bộ trọng số $W$ được sinh ngẫu nhiên nên mạng dự đoán hoàn toàn sai. Quá trình huấn luyện (Training) là việc lặp đi lặp lại chu trình 4 bước trên các **Mini-batch** dữ liệu:

```mermaid
flowchart TD
    F["1. Forward Pass<br/>Tinh du doan y_hat tu W, b hien tai"] --> L["2. Loss Function<br/>Do muc do sai lech giua y_hat va y that"]
    L --> B["3. Backpropagation<br/>Dung Chain Rule truy nguoc tim do doc dL/dW"]
    B --> U["4. Optimizer Step<br/>Cap nhat W, b theo huong giam Loss"]
    U --> F
```

1. **Forward Pass (Lan truyền thẳng):** Đưa đầu vào chạy từ trái sang phải qua từng tầng để tạo ra giá trị dự đoán $\hat{y}$.
2. **Loss Function (Hàm mất mát):** Đo độ tệ của dự đoán bằng một con số duy nhất $L(\hat{y}, y)$. Mục tiêu tối thượng của huấn luyện là **làm cho $L$ nhỏ nhất có thể**.
3. **Backpropagation (Lan truyền ngược):** Đi giật lùi từ hàm Loss ở cuối về đầu mạng để tính **Gradient** ($\frac{\partial L}{\partial W}$ — độ nhạy của sai số đối với từng trọng số).
4. **Optimizer Step (Cập nhật tham số):** Điều chỉnh mọi trọng số $W, b$ ngược chiều với Gradient để giảm sai số ở vòng lặp tiếp theo.

---

### 2.2. Trực giác về Đạo hàm & Lan truyền ngược (Backpropagation)

Hãy hình dung $L$ giống như độ cao của một thung lũng, còn trọng số $w$ là vị trí đứng của bạn trên sườn núi:
* Nếu đạo hàm $\frac{\partial L}{\partial w} > 0$: Tức là tăng $w$ lên sẽ làm $L$ tăng (đang đi lên dốc) $\rightarrow$ Ta cần **giảm $w$** để tụt xuống đáy thung lũng.
* Nếu đạo hàm $\frac{\partial L}{\partial w} < 0$: Tức là tăng $w$ lên sẽ làm $L$ giảm (đang đi xuống dốc) $\rightarrow$ Ta cần **tăng $w$**.

Trong một mạng sâu gồm nhiều hàm lồng nhau $L = f_3(f_2(f_1(w)))$, để biết $w$ ở tầng đầu ảnh hưởng thế nào tới $L$ ở tận cuối, ta dùng **Quy tắc dây chuyền (Chain Rule)** của giải tích:

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial f_3} \cdot \frac{\partial f_3}{\partial f_2} \cdot \frac{\partial f_2}{\partial f_1} \cdot \frac{\partial f_1}{\partial w}$$

**Bí quyết cài đặt bằng Code (Local Gradient):**  
Mỗi tầng (`Layer`) không cần biết toàn bộ mạng lớn ra sao. Nó chỉ cần làm đúng 2 việc:
1. Lưu lại đầu vào $X$ trong lúc chạy `forward(X)`.
2. Khi nhận được gradient dội từ tầng sau về (`dout` $= \frac{\partial L}{\partial \text{out}}$), nhân nó với đạo hàm cục bộ của riêng tầng đó để tính `dW`, `db` và trả lại `dX` cho tầng đứng trước.

Với tầng `Linear` thực hiện phép tính $Z = XW + b$ (với $X \in \mathbb{R}^{B \times n_{\text{in}}}, W \in \mathbb{R}^{n_{\text{in}} \times n_{\text{out}}}, b \in \mathbb{R}^{1 \times n_{\text{out}}}$), khi nhận $dZ = \frac{\partial L}{\partial Z} \in \mathbb{R}^{B \times n_{\text{out}}}$:

$$dW = X^T \, dZ \in \mathbb{R}^{n_{\text{in}} \times n_{\text{out}}}, \qquad db = \sum_{i=1}^{B} (dZ)_i \in \mathbb{R}^{1 \times n_{\text{out}}}, \qquad dX = dZ \, W^T \in \mathbb{R}^{B \times n_{\text{in}}}$$

---

### 2.3. Tối ưu hóa bằng Gradient Descent và Adam Optimizer

**Gradient Descent cơ bản (SGD):**
$$\theta \leftarrow \theta - \eta \cdot g$$
Trong đó $\theta$ là tham số ($W$ hoặc $b$), $g = \frac{\partial L}{\partial \theta}$, và $\eta$ là **Tốc độ học (Learning Rate)**.

**Tại sao ta dùng Adam thay cho SGD thuần?**  
SGD thuần dùng chung một bước nhảy $\eta$ cho mọi trọng số, nên dễ bị kẹt hoặc rung lắc mạnh trên bề mặt dốc hẹp. **Adam (Adaptive Moment Estimation)** khắc phục bằng cách theo dõi đồng thời:
1. **Động lượng bậc 1 ($m$ — Momentum):** Trung bình trượt hàm mũ của gradient (giống hòn bi lăn có quán tính, giúp vượt qua điểm yên ngựa và giảm rung lắc).
2. **Độ lớn bậc 2 ($v$ — RMSProp):** Trung bình trượt bình phương gradient (tự động thu nhỏ bước nhảy cho những tham số biến động mạnh và phóng to bước nhảy cho những tham số ít thay đổi).

Công thức cập nhật của Adam tại bước lặp thứ $k = 1, 2, \dots$:
$$m_k = \beta_1 m_{k-1} + (1 - \beta_1) g_k$$
$$v_k = \beta_2 v_{k-1} + (1 - \beta_2) g_k^2$$
Hiệu chỉnh độ lệch khởi tạo bằng 0 (*Bias Correction*):
$$\hat{m}_k = \frac{m_k}{1 - \beta_1^k}, \qquad \hat{v}_k = \frac{v_k}{1 - \beta_2^k}$$
Cập nhật tham số:
$$\theta_k = \theta_{k-1} - \eta \frac{\hat{m}_k}{\sqrt{\hat{v}_k} + \epsilon}$$
*(Giá trị chuẩn mặc định: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\eta = 0.001$).*

---

## Phần III: Từ MLP đến Chuỗi thời gian — RNN và sự ra đời của GRU

### 3.1. Điểm yếu "mất trí nhớ" của MLP trên dữ liệu giao thông

MLP xử lý từng dòng dữ liệu **độc lập nhau**: khi dự đoán lưu lượng giờ $t$, nó không tự động ghi nhớ chuỗi diễn biến ở $t-1, t-2, \dots, t-24$ trừ khi ta phải tự tay tạo ra hàng loạt cột `lag` thủ công. Ngay cả khi tạo biến lag, MLP vẫn xem các biến đó như những cột rời rạc không có cấu trúc tuần tự thời gian.

### 3.2. Mạng Hồi quy (RNN) và "Tờ giấy nháp trí nhớ"

**RNN (Recurrent Neural Network)** cấp cho mô hình một biến trạng thái ẩn $h_t$ (**Hidden State** — giống một tờ giấy nháp trí nhớ) truyền dọc theo trục thời gian:

```mermaid
flowchart LR
    H0["h_prev = 0"] --> R0["Cell t=0 (x_0)"]
    R0 -->|h_0| R1["Cell t=1 (x_1)"]
    R1 -->|h_1| R2["..."]
    R2 -->|h_T-2| RT["Cell t=T-1 (x_T-1)"]
    RT -->|h_T-1| HEAD["MLP Head -> Du doan y_hat"]
```

Điểm đặc biệt: **Tất cả các bước $t = 0, 1, \dots, T-1$ đều dùng chung một bộ trọng số duy nhất** (*Parameter Sharing*). Nhờ vậy mô hình học được quy luật chuyển tiếp tổng quát giữa hai giờ liên tiếp bất kể độ dài chuỗi.

---

### 3.3. Nỗi đau Vanishing Gradient & Tại sao GRU giải quyết triệt để

Trong **Vanilla RNN**, trạng thái ẩn được cập nhật bằng cách ghi đè toàn bộ qua hàm $\tanh$:
$$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b)$$

Khi lan truyền ngược qua $T = 24$ bước thời gian, theo Chain Rule ta phải nhân liên tiếp $24$ lần đạo hàm của $\tanh$ (luôn $\le 1$) với ma trận $W_{hh}$:
$$\frac{\partial h_T}{\partial h_0} = \prod_{t=1}^{T} \text{diag}\big(1 - \tanh^2(a_t)\big) W_{hh}^T$$
Hệ quả:
* Nếu các giá trị riêng nhỏ hơn 1 $\rightarrow$ tích $24$ số nhỏ co về $0$ (**Vanishing Gradient**): RNN không học được mối liên hệ từ 12–24 giờ trước (như giờ cao điểm hôm qua hoặc đầu ngày lễ).
* Nếu các giá trị riêng lớn hơn 1 $\rightarrow$ tích bùng lên vô cực (**Exploding Gradient**): Trọng số biến thành `NaN`.

**Giải pháp của GRU (Gated Recurrent Unit - Cho et al., 2014):**
GRU thay thế phép ghi đè thô bạo bằng cơ chế **Cộng pha trộn tuyến tính có 2 cổng điều tiết**:
1. **Update Gate ($z_t$):** Kiểm soát tỷ lệ giữ lại trí nhớ cũ $h_{t-1}$ và nạp thêm thông tin mới $\tilde{h}_t$. Khi $z_t \approx 0$, gradient đi thẳng qua thành phần $(1 - z_t) \odot h_{t-1}$ mà không bị triệt tiêu bởi hàm $\tanh$!
2. **Reset Gate ($r_t$):** Cho phép xóa bớt thông tin cũ không còn liên quan khi tạo ứng viên trạng thái mới (ví dụ khi chuyển giao từ khung giờ cao điểm ban ngày sang ban đêm hoặc từ ngày thường sang ngày lễ).

*(So với LSTM có 3 cổng và thêm Cell State $c_t$, GRU gọn hơn ~25% số lượng tham số, công thức BPTT sạch hơn gần một nửa và rất ít bị Overfitting trên bộ dữ liệu 40,575 dòng của dự án).*

---

## Phần IV: Đặc tả Toán học Đầy đủ của GRU (Chuẩn Ma trận NumPy)

### 4.1. Quy ước kích thước Tensor (Row-Major)

Toàn bộ công thức dưới đây dùng chuẩn chiều **(Batch ở trục 0, Đặc trưng ở trục cuối)** để ánh xạ trực tiếp sang NumPy:
* $B$: `batch_size` (ví dụ $64$)
* $T$: `seq_len` — độ dài cửa sổ thời gian (ví dụ $24$ giờ liên tiếp)
* $D$: `input_dim` — số đặc trưng đầu vào ở mỗi giờ
* $H$: `hidden_dim` — kích thước trạng thái ẩn GRU (ví dụ $64$)
* Đầu vào chuỗi: $X \in \mathbb{R}^{B \times T \times D}$, tại mỗi bước $t \in \{0, \dots, T-1\}$ lấy lát cắt $x_t = X[:, t, :] \in \mathbb{R}^{B \times D}$.
* Trạng thái ẩn ban đầu: $h_{-1} = \mathbf{0} \in \mathbb{R}^{B \times H}$.

Để tối ưu phép nhân ma trận trong NumPy, ta ghép nối $h_{t-1}$ và $x_t$ theo trục cột thành một vector mở rộng chiều $H + D$.

---

### 4.2. Lan truyền thẳng (Forward Pass) tại bước thời gian $t$

Tại bước $t$, cho $x_t \in \mathbb{R}^{B \times D}$ và $h_{t-1} \in \mathbb{R}^{B \times H}$:

1. **Ghép nối đầu vào:**
   $$u_t = [h_{t-1},\; x_t] \in \mathbb{R}^{B \times (H+D)}$$

2. **Tính Update Gate ($z_t$):**
   $$a_{z,t} = u_t W_z + b_z, \qquad z_t = \sigma(a_{z,t}) \in \mathbb{R}^{B \times H}$$
   với $W_z \in \mathbb{R}^{(H+D) \times H}$, $b_z \in \mathbb{R}^{1 \times H}$.

3. **Tính Reset Gate ($r_t$):**
   $$a_{r,t} = u_t W_r + b_r, \qquad r_t = \sigma(a_{r,t}) \in \mathbb{R}^{B \times H}$$
   với $W_r \in \mathbb{R}^{(H+D) \times H}$, $b_r \in \mathbb{R}^{1 \times H}$.

4. **Tính Trạng thái Ứng viên ($\tilde{h}_t$):**
   $$v_t = [r_t \odot h_{t-1},\; x_t] \in \mathbb{R}^{B \times (H+D)}$$
   $$a_{h,t} = v_t W_h + b_h, \qquad \tilde{h}_t = \tanh(a_{h,t}) \in \mathbb{R}^{B \times H}$$
   với $W_h \in \mathbb{R}^{(H+D) \times H}$, $b_h \in \mathbb{R}^{1 \times H}$ ($\odot$ là phép nhân từng phần tử / Hadamard).

5. **Tính Trạng thái Ẩn mới ($h_t$):**
   $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t \in \mathbb{R}^{B \times H}$$

*(Lưu lại bộ nhớ đệm `cache_t = (x_t, h_prev, u_t, v_t, z_t, r_t, h_tilde)` cho bước $t$ để phục vụ BPTT).*

---

### 4.3. Tầng Đầu ra (MLP Head) & Hàm Mất mát (Huber Loss)

Với bài toán dự báo **Many-to-One** (nhìn 24 giờ quá khứ dự báo giờ tiếp theo), sau khi kết thúc bước $t = T-1$, lấy trạng thái ẩn cuối cùng $h_{T-1} \in \mathbb{R}^{B \times H}$ đi qua đầu ra MLP 2 tầng:

$$p_1 = h_{T-1} W_1 + b_1 \in \mathbb{R}^{B \times M}, \qquad a_1 = \text{ReLU}(p_1)$$
$$\hat{y} = a_1 W_2 + b_2 \in \mathbb{R}^{B \times 1}$$

**Hàm mất mát Huber Loss:**  
Với sai số $e_i = \hat{y}_i - y_i$ và ngưỡng chuyển tiếp $\delta > 0$ (ví dụ $\delta = 1.0$ trên dữ liệu đã chuẩn hóa):

$$L = \frac{1}{B} \sum_{i=1}^{B} \begin{cases} \frac{1}{2} e_i^2 & \text{nếu } |e_i| \le \delta \\ \delta\left(|e_i| - \frac{1}{2}\delta\right) & \text{nếu } |e_i| > \delta \end{cases}$$

**Đạo hàm khởi điểm của Huber Loss:**
$$d\hat{y} = \frac{\partial L}{\partial \hat{y}} = \frac{1}{B} \cdot \text{clip}(\hat{y} - y,\; -\delta,\; \delta) \in \mathbb{R}^{B \times 1}$$

*(Ưu điểm: Vừa mượt khả vi quanh 0 như MSE, vừa giới hạn độ lớn đạo hàm không vượt quá $\delta/B$ khi gặp các giờ đột biến lưu lượng).*

---

### 4.4. Lan truyền Ngược theo Thời gian (BPTT)

Đầu tiên, truyền ngược từ $d\hat{y}$ qua tầng MLP Head sẽ thu được gradient tại trạng thái ẩn cuối cùng $dh_{T-1} \in \mathbb{R}^{B \times H}$.

Sau đó, khởi tạo bộ tích lũy gradient trọng số GRU bằng 0 ($dW_z, db_z, dW_r, db_r, dW_h, db_h = 0$) và chạy vòng lặp **ngược từ $t = T-1$ xuống $t = 0$**.

Gọi $dh_t \in \mathbb{R}^{B \times H}$ là gradient nhận được tại bước $t$ (ở bước $T-1$ là gradient từ MLP Head; ở các bước $t < T-1$ là $dh_{\text{prev}}$ truyền về từ bước $t+1$):

1. **Qua phép pha trộn $h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$:**
   $$d\tilde{h}_t = dh_t \odot z_t$$
   $$dz_t = dh_t \odot (\tilde{h}_t - h_{t-1})$$
   $$dh_{t-1}^{(\text{highway})} = dh_t \odot (1 - z_t)$$

2. **Qua ứng viên $\tilde{h}_t = \tanh(a_{h,t})$ và $a_{h,t} = v_t W_h + b_h$:**
   $$da_{h,t} = d\tilde{h}_t \odot (1 - \tilde{h}_t^2)$$
   Cộng dồn gradient trọng số:
   $$dW_h \mathrel{+}= v_t^T \, da_{h,t}, \qquad db_h \mathrel{+}= \sum_{\text{batch}} da_{h,t}$$
   Đẩy ngược qua $v_t = [r_t \odot h_{t-1},\; x_t]$:
   $$dv_t = da_{h,t} W_h^T \in \mathbb{R}^{B \times (H+D)}$$
   Tách theo cột: $d(r_t \odot h_{t-1}) = dv_t[:, :H]$ và $dx_t^{(h)} = dv_t[:, H:]$. Suy ra:
   $$dr_t = d(r_t \odot h_{t-1}) \odot h_{t-1}$$
   $$dh_{t-1}^{(\text{cand})} = d(r_t \odot h_{t-1}) \odot r_t$$

3. **Qua hai cổng $z_t = \sigma(a_{z,t})$ và $r_t = \sigma(a_{r,t})$:**
   $$da_{z,t} = dz_t \odot z_t \odot (1 - z_t)$$
   $$da_{r,t} = dr_t \odot r_t \odot (1 - r_t)$$
   Cộng dồn gradient trọng số:
   $$dW_z \mathrel{+}= u_t^T \, da_{z,t}, \qquad db_z \mathrel{+}= \sum_{\text{batch}} da_{z,t}$$
   $$dW_r \mathrel{+}= u_t^T \, da_{r,t}, \qquad db_r \mathrel{+}= \sum_{\text{batch}} da_{r,t}$$
   Đẩy ngược qua $u_t = [h_{t-1},\; x_t]$:
   $$du_t = da_{z,t} W_z^T + da_{r,t} W_r^T \in \mathbb{R}^{B \times (H+D)}$$
   Tách theo cột: $dh_{t-1}^{(\text{gates})} = du_t[:, :H]$ và $dx_t^{(\text{gates})} = du_t[:, H:]$.

4. **Tổng hợp gradient truyền tiếp về bước $t-1$:**
   $$dh_{t-1} = dh_{t-1}^{(\text{highway})} + dh_{t-1}^{(\text{cand})} + dh_{t-1}^{(\text{gates})}$$
   $$dx_t = dx_t^{(h)} + dx_t^{(\text{gates})}$$

*Kiểm tra kích thước ma trận:* Mọi phép nhân `u_t.T @ da_z` đều có chiều $(H+D, B) \times (B, H) = (H+D, H)$, khớp tuyệt đối với kích thước $W_z$!

---

## Phần V: Kỹ thuật Ổn định Huấn luyện & Đặc thù Dữ liệu I-94

### 5.1. Cắt gọt Gradient (Global Gradient Norm Clipping)

Dù GRU giải quyết được Vanishing Gradient, chuỗi dài $T = 24$ vẫn có thể gặp đột biến độ dốc (Exploding Gradient) ở các epoch đầu. Trước khi gọi `Adam.step()`, bắt buộc phải thực hiện Global Norm Clipping:

$$g_{\text{norm}} = \sqrt{\sum_{\theta \in \text{params}} \|\nabla_\theta L\|_F^2}$$

Nếu $g_{\text{norm}} > \tau$ (thường chọn $\tau = 1.0$ hoặc $5.0$), thu nhỏ đồng loạt toàn bộ gradient theo cùng một tỷ lệ để giữ nguyên hướng giảm:

$$\nabla_\theta L \leftarrow \nabla_\theta L \cdot \frac{\tau}{g_{\text{norm}} + 10^{-8}}$$

---

### 5.2. Kiểm chứng Đạo hàm số (Numerical Gradient Checking)

Khi tự cài đặt BPTT bằng tay, chỉ cần sai một dấu trừ hoặc một phép chuyển vị `.T` là mô hình vẫn chạy nhưng không bao giờ hội tụ. Do đó **bắt buộc phải viết bài test kiểm chứng đạo hàm** trên một tensor giả nhỏ (ví dụ $B = 2, T = 4, D = 3, H = 2$) trước khi train thật:

Với mỗi phần tử trọng số $\theta_{ij}$, tính đạo hàm xấp xỉ sai phân trung tâm:

$$g_{\text{num}} = \frac{L(\theta_{ij} + \epsilon) - L(\theta_{ij} - \epsilon)}{2\epsilon} \qquad (\epsilon = 10^{-5})$$

So sánh với đạo hàm giải tích $g_{\text{ana}}$ từ hàm `backward()` bằng sai số tương đối:

$$\text{rel\_error} = \frac{|g_{\text{ana}} - g_{\text{num}}|}{\max(|g_{\text{ana}}|, |g_{\text{num}}|, 10^{-8})}$$

Nếu $\text{rel\_error} < 10^{-6}$ trên toàn bộ các ma trận $W_z, W_r, W_h, b_z, b_r, b_h$, khẳng định 100% mã nguồn BPTT đúng tuyệt đối về mặt toán học.

---

### 5.3. Chuẩn hóa dữ liệu (Scaling) & Xử lý đứt quãng thời gian (Time Gaps)

Qua khảo sát trực tiếp tập dữ liệu sạch `data/processed/clean_traffic_data.csv` (40,575 bản ghi từ `2012-10-02` đến `2018-09-30`), có 4 quy tắc sống còn cho nhánh Deep Learning:

1. **Phân chia theo Thời gian (Time-based Split) — Cấm xáo trộn ngẫu nhiên:**
   * **Train:** 2012 – 2016
   * **Validation:** 01/2017 – 10/2017 (dùng cho Early Stopping & tinh chỉnh siêu tham số)
   * **Test:** 11/2017 – 09/2018 (đánh giá cuối cùng công bằng với nhánh Cây & Xác suất)
2. **Bắt buộc chuẩn hóa (`StandardScaler`) bằng NumPy — Không Data Leakage:**
   * Tính `mean` và `std` **duy nhất trên tập Train**, sau đó áp dụng $x_{\text{scaled}} = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}} + 10^{-8}}$ lên cả Train, Val và Test (áp dụng cho cả đặc trưng `X` và biến mục tiêu `y = traffic_volume`).
   * Khi tính `MAE`, `RMSE`, `R²` cuối cùng, biến đổi ngược dự đoán về đơn vị thực tế xe/giờ: $\hat{y}_{\text{real}} = \hat{y}_{\text{scaled}} \cdot \sigma_{y,\text{train}} + \mu_{y,\text{train}}$.
3. **Loại bỏ đa cộng tuyến `0.82`:**
   * Không đưa `flood_mm` vào đầu vào vì có tương quan tuyến tính $0.82$ với `rain_1h` (đã phát hiện trong EDA).
   * Mã hóa tuần hoàn $\sin/\cos$ cho `hour` và `month`; One-Hot cho `day_type` (Weekday / Weekend / Holiday).
4. **Cắt cửa sổ trượt (Sliding Window) an toàn qua 2,588 chỗ đứt quãng:**
   * Dữ liệu có 2,588 khoảng nhảy thời gian $> 1\text{h}$ (trong đó khoảng trống lớn nhất lên tới 307 ngày).
   * Thuật toán cắt cửa sổ bắt buộc phải kiểm tra `date_time_iso.diff() == 1 hour` liên tục trên cả $T = 24$ bước; tuyệt đối không để một chuỗi nối tắt qua khoảng trống. Với `seq_len = 24`, tập dữ liệu cung cấp **28,871 chuỗi liên tục hợp lệ hoàn toàn**.

---

## Phần VI: Thiết kế Kiến trúc Code From Scratch bằng NumPy

Đường ống mã nguồn được tổ chức thành một mini-framework độc lập tại `src/dl_scratch/` theo kiến trúc hướng đối tượng mô-đun hóa:

```text
src/
└── dl_scratch/
    ├── __init__.py
    ├── preprocessing.py   # Time-based split, StandardScaler, kiểm tra gap & cắt chuỗi 24h
    ├── layers.py          # Linear (He/Xavier), ReLU, Dropout, GRULayer (forward + BPTT)
    ├── losses.py          # MSELoss, HuberLoss
    ├── optimizers.py      # Adam Optimizer, clip_grad_norm
    ├── grad_check.py      # Kiểm thử đối chiếu Numerical vs Analytical Gradient
    └── models.py          # MLPRegressor (Baseline) và GRURegressor (Chủ lực + Early Stopping)
```

### Lộ trình thực hiện đề xuất:
1. **Bước 1:** Xây dựng `layers.py`, `losses.py`, `optimizers.py` và chạy `grad_check.py` đảm bảo sai số đạo hàm `< 1e-6`.
2. **Bước 2:** Xây dựng `preprocessing.py` xử lý chuẩn hóa và cắt chuỗi không gap từ `data/processed/clean_traffic_data.csv`.
3. **Bước 3:** Huấn luyện **MLP Baseline** để lấy mốc đối chứng nội bộ (`MAE`, `RMSE`, `R²`).
4. **Bước 4:** Huấn luyện **GRU Sequence Regressor**, vẽ biểu đồ Loss hội tụ (Train vs Val) và đối chiếu đường dự báo thực tế theo giờ với đáp án thật, phục vụ báo cáo tổng kết cùng thành viên làm Cây & Xác suất.

---
*Tài liệu lý thuyết và đặc tả kỹ thuật phục vụ giai đoạn triển khai Deep Learning From Scratch — Đồ án IT4930-KHDL.*
