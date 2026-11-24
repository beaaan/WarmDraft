You are writing the initial weights of a small **compositional** neural-network text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt and submitting your reply: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

Vietnamese customer reviews of products and apps from e-commerce sites (phones, apps, fashion, cosmetics). Class 'complaint': the review reports a problem, defect, bad service or unmet expectation, even if it also praises something. Class 'non_complaint': the review reports no problem.

Classes, in output order: `non_complaint`, `complaint`

## The network

- Input: a binary bag-of-words vector over the 2000 vocabulary terms listed below. A term is 1 if it occurs in the text, else 0. Terms are lowercased unigrams and bigrams (two tokens joined by one space). Placeholders: `<url>` any link, `<phone>` a phone number, `<email>` an email address, `<num>` any number, and masked fields such as `<money>`, `<name>`, `<date>`, `<time>`.
- Hidden layer: exactly 16 units, `h_j = ReLU(bias_j + sum over terms of weight_j[term] * x[term])`.
- Output layer: one logit per class, `logit_c = bias_c + sum_j weight_c[j] * h_j`, followed by softmax.

Every weight you do not write starts near zero, and the network will afterwards be trained on labelled examples starting from your weights.

## Compositional ReLU Design Principles (Important!)

Because each hidden unit applies `ReLU(bias_j + sum_i w_ji * x_i)`, a unit with `bias_j = 0` and only positive weights behaves like a simple linear keyword sum. To exploit the 2-layer ReLU architecture genuinely on noisy natural language, allocate your 16 hidden units across THREE circuit roles:

1. **High-coverage lexical cue detectors (6–8 units, `bias` in `[-0.2, 0.2]`):** Strong positive weights on core class-specific vocabulary terms so ordinary texts have reliable zero-label coverage.
2. **Negation-inhibited / contrast-guarded units (`NOT` gates, 4–5 units, `bias` in `[-0.2, 0.1]`):** Pair positive cue terms (`+1.0` to `+2.0`) with **strong negative inhibitory weights (`-1.5` to `-3.0`)** on negation, contrast, or counter-evidence tokens present in the vocabulary (e.g., `không`, `chưa`, `chẳng`, `thiếu`, `nhưng`, `not`, `no`, `n t`, `never`, `but`, or carrier/legitimate tags that cancel spam cues). When negation or counter-evidence is present, `ReLU` clamps the unit to `0` instead of firing falsely.
3. **Conjunction / disambiguation detectors (`AND` gates, 4–5 units, `bias` in `[-1.0, -0.6]`):** Use a **negative bias** (`-0.6` to `-1.0`) with two complementary sets of terms weighted around `+0.6` to `+1.0` each, so a single ambiguous term alone stays clamped at `0` (`ReLU(bias + w_a) <= 0`), and the unit fires **only when two disambiguating cues co-occur** in the same message (e.g., positive quality term + contrast/complaint cue, or link/offer term + scam urgency cue, or emotion cue + intensifier/context).

Connect all 16 units carefully in `output.weights` (check exact 0-based unit index alignment so no unit is shifted or zeroed by accident).

## Rules

- Exactly 16 hidden units. Each has a `name`, a `bias` in [-1, 1], and `weights`: at most 60 vocabulary terms, each with a weight in [-3, 3]. Use only terms copied exactly from the vocabulary; terms not in it are discarded.
- Output: `bias` with one number per class and `weights` with, per class, a list of 16 numbers (one per hidden unit, in order), all in [-3, 3].
- Reply with one JSON object and nothing else, in this shape:

```json
{
  "hidden_units": [
    {"name": "...", "bias": 0.0, "weights": {"term": 1.5, "other term": -2.0}}
  ],
  "output": {
    "bias": {"non_complaint": 0.0, "complaint": 0.0},
    "weights": {"non_complaint": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "complaint": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
  }
}
```

## Vocabulary (2000 terms, most frequent first)

không
hàng
được
có
rất
<num>
nhưng
thì
là
giá
đẹp
và
mình
mà
lại
cho
giao
một
như
này
đánh
tốt
cửa
người
cửa hàng
bài
đánh giá
nên
đủ
sản
đầy
đã
đầy đủ
tôi
nhiều
khi
mua
bài đánh
giá đầy
game
dụng
phẩm
cũng
với
sản phẩm
để
bị
mới
quá
hay
của
còn
rồi
chơi
thấy
giao hàng
nhanh
sao
hơn
dùng
làm
mong
trong
gì
hình
chất
phải
ra
sẽ
nhận
vào
chỉ
vậy
các
thể
lần
lắm
ứng
nữa
màu
đặt
không có
về
hơi
vẫn
cái
luôn
nó
vì
đi
bạn
thích
đúng
ứng dụng
cả
chưa
cảm
tiền
từ
lượng
nào
ngày
lên
biết
những
sau
star
đó
sử
lỗi
<num> star
nói
sử dụng
thêm
khác
ơn
quả
gói
lúc
đến
bảo
có thể
hàng nhanh
ạ
vải
da
chất lượng
đóng
nếu
phần
trên
giờ
nhật
hết
lòng
máy
tài
tải
điện
đầu
mọi
nhà
xem
đăng
dễ
mặt
vừa
trước
thời
tin
cứ
mặc
nha
thế
bản
hài
mất
đóng gói
tặng
báo
đồ
hợp
cập
em
hài lòng
thoại
khá
học
muốn
quần
đang
gian
dù
chính
khoản
ý
hộ
hành
không được
tự
mấy
anh
nhé
phục
điện thoại
ở
thật
tài khoản
lâu
sự
mọi người
phát
cảm ơn
cập nhật
số
thời gian
ủng
admin
tính
ủng hộ
giống
nhận được
rất tốt
tiếng
xài
cần
tuyệt
khó
tại
qua
nhất
thôi
chứ
hiện
mỗi
nhập
tệ
xong
bình
ai
ap
giúp
đây
tiếp
đề
rất hay
vọng
vô
vui
cỡ
hiệu
gửi
ok
xuất
cách
thường
cáo
nay
rất nhiều
thông
do
yêu
các bạn
tình
đâu
hãng
thử
kết
mẫu
theo
không biết
không thể
liên
năng
thận
điều
đều
cẩn
cẩn thận
mà không
nhắn
ổn
game này
khắc
thành
chắc
việt
đổi
bao
dịch
khắc phục
xoá
chịu
cũng không
thất
rất thích
trò
mở
ảnh
nghe
rẻ
thì không
áo
đăng nhập
bắt
bán
cực
ăn
như vậy
thứ
động
chọn
cùng
nhiên
quà
sai
hoạt
không thấy
kích
thất vọng
trong khi
của mình
nhân
tôi không
lazada
việc
xin
kèm
mụn
đơn
đẹp lắm
dung
quả người
trả
tuyệt vời
vời
chung
càng
gần
k
khách
nguyên
người cáo
nhỏ
rất đẹp
tâm
lại không
mỏng
người chơi
giảm
kem
nhìn
nhưng không
nên mua
sửa
bằng
công
hiểu
hộ cửa
tra
tạo
vấn
độ
chính hãng
gọi
son
ít
mịn
bảo hành
cho <num>
lý
trang
y
hoặc
tôi đã
tới
cao
hôm
nạp
sáng
toàn
hàng giao
hỏi
kiểu
xác
dép
với giá
chuyển
cài
có một
của tôi
hiệu quả
hàng không
kích hoạt
tại sao
điểm
ơn cửa
bên
cũ
hãy
kiểm
rất hài
rất với
đáng
đồng
bộ
tuy
chán
chút
hàng <num>
mùi
mềm
phiên
tìm
viên
con
hàng đẹp
ngoài
thiện
trò chơi
vài
mình không
xét
chữ
giải
nghĩ
quần đẹp
thông báo
tục
đừng
ưng
bình thường
chơi game
chế
giá tiền
mã
<num> ngày
chỉ có
lấy
mong admin
mong nhà
rõ
<num> k
hạn
không phải
mãi
như hình
như thế
tay
tôi rất
ơi
làm ăn
rửa
ích
dài
phiên bản
phẩm tốt
sản xuất
tiện
cám
cám ơn
nhận hàng
nói chung
đợi
chờ
gói cẩn
hợp với
mình đã
tuần
vị
màn
nạ
quan
tháng
hoạt bảo
mặt nạ
vào được
vụ
cho cửa
cho người
chuẩn
chỉnh
hộp
mượt
nhưng mà
sẽ ủng
vấn đề
đẹp nhưng
facebok
hay nhưng
kiểm tra
mặc dù
nhà phát
thương
cầu
hàng rất
hồi
không đúng
lời
được <num>
bỏ
game rất
hoàn
lag
mang
mua hàng
nhau
nhưng vẫn
nhẹ
phát triển
phù
rửa mặt
tin nhắn
triển
uy
bây
chậm
cải
dụng này
hang
khách hàng
nhà sản
này rất
sữa
thật sự
định
bây giờ
là một
những người
phù hợp
positive
thiếu
vẫn không
đầm
cấp
lớn
nghiệm
năm
quốc
rộng
sau khi
sớm
ta
âm
game hay
ghi
khuyến
liệu
minh
màn hình
mạng
ngay
nhắn tin
nhớ
thì lại
trình
tạm
<num> lần
bị lỗi
chẳng
loại
may
thân
trắng
trừ
tín
tối
cho mình
chức
dầu
khó chịu
thi
thiết
thoát
tất
xanh
đặt hàng
đọc
<num> <num>
có nhiều
không bị
nam
tải về
được nhưng
bất
cài đặt
ngắn
nhiệt
nền
quà tặng
thực
xem xét
chắn
cảm thấy
hoá
hàng chính
hồng
i
khoá
mật
nhiệt tình
nổi
seal
tuy nhiên
tưởng
đây là
đã nhận
chạy
chắc chắn
khô
kì
lại thì
mình thấy
phí
rất được
thế nào
tính năng
tất cả
tặng kèm
từng
uy tín
viết
đặc
bán hàng
chỗ
chủ
cải thiện
dụng rất
huỷ
nghị
ngày càng
phát hành
shiper
sinh
thứ <num>
trời
trợ
vật
được không
biệt
chức năng
giác
không vào
mình mua
một số
quá tệ
tiếng anh
đen
đơn hàng
đường
được tặng
chai
chân
giống hình
hữu
mình rất
nhiều người
này thì
thanh
thay
tác
tự động
yêu cầu
cũng được
danh
hoạ
hàng thì
không còn
kiện
là không
là được
lưu
lần đầu
một lần
nghĩa
rất là
tôi thấy
tư
xấu
đúng mẫu
đề nghị
<num> không
bấm
chả
giá <num>
hai
hề
hệ
khi tôi
không cho
tiếng việt
vãi
xuống
được hàng
chống
cảm giác
gia
giao nhanh
kiếm
lắm ạ
mua <num>
mỗi lần
nguyên seal
nhạc
siêu
sữa rửa
thế này
trải
tôi có
tốt nhưng
việt nam
đấy
đối
bản mới
chuyện
có <num>
h
không hài
kĩ
là sao
lồn
mau
mẹ
người khác
thoát ra
thú
video
wifi
xe
buồn
bật
c
chơi được
câu
dẫn
dễ thương
facebook
không hề
nhiều lần
nhưng khi
nhờ
nước
phẩm rất
quay
tiếp tục
tí
tắt
tốn
tự nhiên
xác nhận
đồ hoạ
hình ảnh
hôm nay
khiến
khoảng
khuyến mãi
không hiểu
không nhận
kiến
lừa
mà giao
mình dùng
rất tuyệt
sức
trung
trải nghiệm
tốt hơn
từ vựng
vựng
xíu
yên
đôi
được một
đứng
bực
giá rẻ
hỗ
khẩu
m
mà mình
môi
người dùng
trả lời
tầm
tập
và có
và không
vào game
vậy mà
ấy
chúng
hơn nữa
không giống
mình đặt
một chút
rat
thâm
trung quốc
tả
xế
y hình
đỏ
bổ
cho tôi
chơi này
chưa biết
chị
da mình
diện
dùng rất
giới
gói hàng
hàng được
hút
hỗ trợ
kem nền
làm sao
mạnh
nhân viên
nên không
pin
quá nhiều
rất vui
sale
trở
tài xế
tải lại
xử
yên tâm
đỡ
ban
cuối
có những
dòng
dùng được
game thì
gặp
hay và
làm gì
lập
mà lại
màu xanh
mật khẩu
người nên
nhiêu
phản
thì nó
thì phải
thì tôi
thú vị
thơm
tiên
trí
tổng
bao giờ
chứ không
có gì
có phần
giao đúng
hack
hướng
kỳ
luận
mắt
nhưng có
nhưng mình
sách
sửa lại
to
trọng
vẫn chưa
xem lại
được lắm
đặt <num>
anh em
chấp
chất vải
còn lại
có thêm
dung lượng
dụng tốt
giao màu
hơi mỏng
không thích
kia
kí
ngon
nhanh đóng
nhân vật
rất khó
t
thu
thông tin
thống
thủ
túi
tăng
vẻ
á
đang chơi
đội
bao nhiêu
bình luận
cho khách
chơi thì
co
gì mà
họ
khuyên
liên tục
ma
mình có
mình cũng
một cái
người ta
ngữ
phút
rất nhanh
s
sang
sau đó
sạch
số điện
thấy có
trong game
trạng
và rất
zalo
à
đúng như
ưng ý
bé
có quà
cố
dịch vụ
gây
góp
hiện tại
hàng đúng
hữu ích
khoản của
kém
kết nối
luyện
lí
lượng tốt
mà tôi
mà vẫn
màu đẹp
mái
nặng
nối
riêng
tiếng nhật
tương
tượng
tẩy
đấu
<num> cái
<num> h
<num> rồi
chấp nhận
cung
cày
có điều
cộng
dép đẹp
dụng được
e
gì i
hoài
khi mình
khỏi
là có
lỗi này
lợi
nhưng tôi
nào cũng
nâng
quyết
ràng
rách
sao không
thoải
thoải mái
thì được
thức
trước khi
tình trạng
vip
vàng
vải đẹp
êm
đã bị
đó là
đúng màu
đặt màu
<num> mà
<num> sao
bè
bạn bè
bớt
cam
chi
chơi rất
chất liệu
chế độ
càng ngày
dưới
g
giao không
gần đây
hàng làm
hát
hơi rộng
hẳn
không nên
kỹ
là <num>
lại là
lần sau
mô
mục
nội
phẩm được
rõ ràng
rất ưng
thấm
thị
tinh
trường
vi
xúc
đảo
đặc biệt
đẹp giao
ad
bài hát
có rất
dàng
dành
dễ dàng
gọi điện
hàng có
hàng này
học tiếng
không như
kinh
kêu
lạc
lại bị
lại được
lần này
lắm nha
màu hồng
máu
mình nghĩ
một ngày
mới dùng
mới được
người không
nhu
nên có
nếu có
quả nó
rồi nhưng
sẽ có
thấy rất
thẻ
trị
tôi muốn
tôi phải
tốt giao
ví
vận
vệ
xét lại
đài
đúng cỡ
<num> thì
chiến
cho các
của người
game có
giúp tôi
giữa
gì cả
gần <num>
hay bị
hàng cũng
hạn sử
không sao
lúc trước
màu trắng
mô tả
một cách
nhiều hơn
nhấn
nhất là
này không
nên cho
nên chưa
nút
phần mềm
phẩm này
rồi mà
tem
thì cũng
thì quá
thường xuyên
tiền thì
toán
tên
tư vấn
tức
từ đầu
xuyên
đưa
đầu tiên
đồ đẹp
admin xem
báo lỗi
bản cập
bảo vệ
chương
chật
cái này
cân
dành cho
dày
dân
dạo
game không
giảm giá
grab
hút máu
hơn <num>
hẹn
hệ thống
ko
kể
lại cho
lừa đảo
một tuần
nhung
nhỉ
nên mình
nói là
nắng
phản hồi
phẩm dùng
rất dễ
rất tệ
test
thì có
tiêu
tôi cũng
tế
tổng đài
vai
với các
đa
đã có
ấn
ức
bóng
bạn có
cho lắm
cho những
chung là
chính xác
chương trình
chỉnh sửa
cá
cũng như
cũng rất
dụ
giao diện
giật
giống như
hàng bán
hàng cho
hàng kích
hàng tốt
hơi khó
hơn một
liên lạc
lạ
lắm nhưng
màu đen
mát
mới biết
mới nhận
nen
như mình
nhầm
nhập lại
này là
nếu không
phạm
rằng
sắc
tai
thanh toán
thua
thêm một
tiki
tuổi
tôi mong
tướng
tận
vẫn còn
vậy là
đăng kí
đẹp vải
<num> nhưng
<num> tuần
bạn nào
c bài
cho em
chơi không
chống nắng
còn có
có tiếng
cực kì
dạng
fix
giúp mình
khi cập
khi nhận
ký
kế
kết quả
liên kết
lòng về
lọ
mong đợi
mà nó
ngày <num>
ngờ
nhanh chất
nhiệm
nhận xét
nè
nó không
nữa thì
phiền
quyền
ra ngoài
tiết
trong hình
tôi bị
tầm giá
vẫn có
vận chuyển
với lại
áo đẹp
đơ
được nữa
đẹp chất
địa
đối với
bất tiện
bọt
chiều
chuyến
chưa dùng
còn không
cũng có
cộng đồng
cục
của cửa
danh tính
dùm
game chơi
giá cả
góp ý
hi
hàng của
hàng e
hàng quá
kan
kan gì
làm cho
lại từ
lần rồi
mà còn
mất thời
ngồi
nha mọi
như là
nhưng cũng
nhưng lại
nên rất
nó cứ
nóng
out
phong
phát âm
rất hữu
sao mà
sẽ tiếp
sợ
thành công
thì bị
tiếc
trò này
tuýp
tuỳ
tôi chơi
tôi nghĩ
tẩy trang
với da
được mong
đẹp nha
đến <num>
để có
<num> phút
<num> tháng
ac
chuyên
chơi lại
chưa thấy
chết
chỉ cần
cuộc
còn được
có tâm
căng
cũng bị
cơ
dùng tốt
fre
giao <num>
giao hang
giải quyết
gogle
hiện lên
hạn chế
khi mua
khi đó
không vừa
không đẹp
la
lai
load
lý do
lại có
lịch
lớp
mình mới
mình sẽ
món
mọi thứ
mờ
n
nhật phiên
nhắc
nạp tiền
nắp
nửa
online
phải có
phẩm đẹp
rồi không
samsung
sẽ không
sự kiện
sự rất
thiết kế
thì mình
thực sự
trên lazada
trận
tôi cảm
tốc
tội
và tôi
xa
ý kiến
đã mua
được có
được nhiều
đẹp như
đổi lại
<num> năm
ai cũng
bàn
bảng
bắt đầu
bệnh
bị mất
cho thêm
chưa có
cá nhân
có khi
có mùi
cỡ <num>
cực kỳ
dùng một
dưỡng
game như
giả
hinh
hiển
hiểu sao
huỷ đơn
hướng dẫn
hưởng
khoảng <num>
không chơi
không đăng
long
lâu dài
lòng với
lúc nào
lúc đầu
lại và
mua lần
mua một
mua thêm
màu <num>
mình <num>
mặc vừa
một thời
nhanh sản
nhờn
nph
nâng cấp
nội dung
p
quá đẹp
r
sau <num>
sever
sài
sẻ
thay đổi
thưởng
toi
trì
trẻ
tôi vẫn
tốt nhất
tục ủng
v
vng
ví dụ
văn
vẫn bị
vết
với những
xin lỗi
xoá game
xảy
xảy ra
yếu
đáp
đăng ký
được rất
đặt lại
đẹp rất
ức chế
<num> sản
ap này
bài viết
báo là
bạn nên
bảo là
bị khoá
cai
chia
cho game
chê
chí
chóng
chú
cây
còn nhiều
có vẻ
cấu
cỡ lồn
của bạn
da mặt
dùng thử
dễ chịu
email
ghét
giải thích
gì hết
gửi tin
hay hơn
hiển thị
hàng rồi
hàng đã
hàng đóng
hàng ơi
hại
hợp lý
khác nhau
liền
lo
là game
là rất
lượng sản
lượng thì
lần <num>
lắm cửa
lựa
lực
m <num>
mesenger
mini
moi
mà khi
mình là
móp
một tháng
mở ra
mức
nha cửa
nho
nhập vào
nơi
quên
san
star vì
sơ
t bài
thì sẽ
thận giao
tìm kiếm
tôi đang
tông
tạo ra
tải game
ung
vui lòng
xu
xuất hiện
đòi
đẹp y
địa chỉ
đợt
ơn nhà
ẩm
<num> g
<num> giao
<num> mình
<num> s
bình chọn
bổ ích
bực mình
check
chúc
chơi một
chỉ cho
chỉ là
chục
coi
cũng phải
cầm
di
dính
dù đã
dấu
dữ
game thủ
ghê
giản
gàu
hay có
hoạ đẹp
hàng nhiều
hàng và
hôm qua
hôm sau
hơi lâu
hơn cả
in
kem chống
khá nhiều
không làm
không mặc
kiểu gì
luyện tập
lại phải
lại để
lần thứ
mong là
mong muốn
màu đỏ
mình chưa
mình phải
một ứng
mới có
nhưng hơi
nào của
nên tôi
nên tải
nó lại
pháp
phụ
quan trọng
quá thất
quá trời
quân
rít
sao lại
siêu nhanh
thái
thân thiện
thì vẫn
thích lắm
thấy cũng
thể chơi
trong tầm
truyện
trâu
twiter
tạm được
tốt rất
tốt và
tử
vòng
vô cùng
vải hơi
vậy thì
với sản
xoá đi
xử lý
yêu thích
đã dùng
được cái
được game
được luôn
đặt cỡ
đến khi
<num> là
ban đầu
biết là
bạn không
bấm vào
bởi
chúng tôi
chưa được
chửi
các ứng
cái gì
có hàng
cũng đẹp
cảnh
duy
dụng nên
dữ liệu
form
giáo
giải trí
hay không
hi vọng
hoạt động
hàng chất
hàng cẩn
hàng nhưng
hàng tiếp
hàng uy
khi giao
khá tốt
không bao
kết bạn
là mình
lưng
lắm luôn
lẽ
miễn
miễn phí
mong cửa
mua được
màu da
mắc
mỗi ngày
mới tải
nhanh chóng
nhiệm vụ
nhưng nó
này tôi
này vì
này để
nó lý
nó rất
nạ nên
phá
phép
phải nói
phẩm chính
phẩm không
phục được
rất ok
suốt
thiết bị
thiệt
thêm nhiều
thì hay
thì nên
tik
tik tok
tiện lợi
tok
trang phục
tôi mua
tốt nên
va
vi phạm
viên giao
vào lại
vì nó
vải được
về chơi
vị trí
với mình
xài rất
xài được
đem
điều này
điện tử
đoạn
đành
đã làm
đất
đầm đẹp
đặt xe
để cho
để người
<num> p
ap rất
bôi
bạn đã
che
chăm
chưa nhận
có cách
cũng khá
của game
d
duoc
dài dài
dáng
dẹp
ful
giờ thì
gì đó
gói chắc
gỡ
hiệu hoá
hoi
hàng cực
hàng lâu
hàng mình
hàng mới
hàng siêu
hãy cho
hơi nhỏ
hơi thất
hơn và
hội
khoản mới
khoẻ
khung
không cần
không gửi
kiềm
kiềm dầu
lót
lệ
lỗ
lỗi không
lựa chọn
mal
mà cứ
mình chơi
mình thì
mình và
mình vẫn
mùa
mất tiền
một vài
người mua
nhan
nhiều bài
nhiều bạn
nhãn_hiệu
như không
như mong
như quả
nhờ cửa
này có
này mong
này nhưng
nó có
nản
phim
phẩm chất
play
quan tâm
quá tuyệt
quá được
rất mong
rồi còn
sao tôi
se
sinh viên
sát
sạc
sắp
thêm phần
thì rất
thì đừng
thấp
thấy không
tinh chất
trôi
trễ
trở lại
tác dụng
tôi chỉ
tạo tài
tốt cho
voi
vua
và còn
vào thì
vào tài
vì không
vô hiệu
vô được
vùng
với người
xin cảm
xinh
đi tải
đã được
đó tôi
đường may
được mình
được thì
được ạ
đắt
đẹp giống
<num> có
an
ba
bo
buộc
bảo mật
bị đứng
cho mọi
chào
chính sách
chó
chơi hay
chưa sử
chụp
cuối cùng
càng tệ
có cái
có vấn
cấu hình
cồn
cứ bị
da dầu
dám
dây
dùng <num>
dạo này
em không
giá tốt
giữ
gmail
god
goi
gói kĩ
ho
hoàn toàn
hàng trong
hãy tải
hình nhưng
hơi bị
hơi ngắn
hấp
hề có
học được
khi không
khoản cũ
khá hay
khá là
không nghe
không quá
không ạ
kèm theo
kéo
l
liên hệ
là hay
làm mình
làm tôi
làm việc
lên màu
lí do
lần nào
mai
mua màu
mà cửa
mình mong
mình vào
mất <num>
mấy ngày
mỗi tội
một game
một năm
mới nguyên
ngôn
ngôn ngữ
nhiều lúc
nhiều từ
nhưng giao
nhưng sao
nhận danh
nhật lại
những bài
nv
này và
out ra
phải xoá
phấn
phẩm của
phục vụ
phủ
ra thì
rất hiệu
rất lâu
rồi thì
sau một
star cho
star luôn
số lượng
số tiền
tai nghe
thoại của
thái độ
thèm
thích nhất
thư
thấm nhanh
thậm
thể làm
thời trang
tranh
truy
tôi cho
tôi là
tôi sẽ
tươi
tố
voan
và được
váy
văng
vải mỏng
vải tốt
vẫn bình
vậy không
về chất
với bạn
xong rồi
xếp
ông
điển
đó thì
đúng hàng
đơn giản
được mà
được nên
được rồi
đại
đảm
ảnh hưởng
<num> m
<num> tôi
a
admin ơi
bang
biết được
bong
bos
bung
bản thân
bị rách
bị trừ
bọn
cho hỏi
cho một
chọn <num>
code
các bài
có mỗi
có người
có tiền
có vài
cũng tốt
cũng đã
cả <num>
cố gắng
cốt
cứ báo
cực nhanh
da không
dễ hiểu
dụ như
dụng không
dừng
