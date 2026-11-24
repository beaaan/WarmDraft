You are writing the initial weights of a small **compositional** neural-network text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt and submitting your reply: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

Vietnamese SMS messages received on mobile phones. Class 'ham': legitimate messages, including OTP codes, bank and carrier notifications, and lawful advertising. Class 'spam_or_scam': unsolicited spam or fraud attempts, e.g. impersonating banks, police or carriers, fake prizes, suspicious links, loan or job scams.

Classes, in output order: `ham`, `spam_or_scam`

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
    "bias": {"ham": 0.0, "spam_or_scam": 0.0},
    "weights": {"ham": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "spam_or_scam": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
  }
}
```

## Vocabulary (2000 terms, most frequent first)

<num>
<money>
<url>
<number>
<time>
dang
ngay
nhan
trong
quy
<number> <money>
de
để
khach
tb
quy khach
tai
cskh
bao
gia
chi
cskh <number>
tại
khi
gui
ma
nhận
cho
data
lh
tin
của
ngày
vui
soan
thuc
ky
luc
dụng
tại <url>
bạn
so
tien
có
khách
hieu
otp
hieu luc
cua
cuoc
và
quý
va
hien
thông
gửi
den
ký
dang ky
truy
được
<num> <money>
quý khách
ma otp
tran
tran trong
thuc hien
gui <num>
từ
đăng
<num> gui
dung
nguoi
nhanh
tài
luc <time>
phí
co
so tien
otp <num>
vào
<date>
viettel
khoản
soạn
tien <money>
thue
<money> <time>
thue bao
tiết
tu
<num> hieu
dang thuc
gọi
khach dang
thanh
nguoi nhan
<money> ma
chi tiết
cuoc <money>
<name>
đăng ký
ban
gửi <num>
<money> tran
long
tặng
<time> cskh
gói
hạn
tk
lh <num>
sử
<num> <num>
<tb>
bao <number>
qua
<num> gb
gb
giá
vui long
khong
chuyen
dich
han
sử dụng
tài khoản
nay
tc
hàng
mb
ưu
đãi
ưu đãi
không
tiền
điện
cap
<num> mb
chuyen tien
cập
den tk
hien chuyen
số
tai <url>
cước
khoan
qc
theo
báo
trên
<name> so
nhan <name>
sau
vu
<num> den
<num> ngày
tai khoan
đến
các
de dang
nhanh <num>
tien nhanh
đã
phi
tk nguoi
đồng
dich vu
xem
moi
<num> de
<num> gửi
của bạn
data <time>
goi
ngay <num>
vao
chỉ
công
duoc
lh <number>
trọng
vinaphone
da
tham
liên
lòng
mb data
tc <num>
trân
trân trọng
my
thong
truy cập
mạng
<qc>
giao
vui lòng
hệ
thông tin
tren
cao
với
choi
kết
la
hết
sẽ
tiet
truy cap
chối
mien
từ chối
dịch
miễn
miễn phí
tang
thông báo
ứng
cần
tham gia
trị
chuyển
cua ban
mien phi
tiết lh
tra
xac
gia hạn
hoac
chối qc
hoặc
hội
k
link
soạn tc
<number> soan
chi tiet
dai
gói cước
qc soạn
su
thoại
do
nam
nhắn
thu
uu
an
bảo
gui <number>
nhất
sinh
<money> từ
bị
cong
khuyến
nạp
quà
uu dai
cấp
se
thẻ
<money> <num>
<url> de
hoàn
su dung
cua quy
gb data
minh
toan
tri
vụ
điện thoại
ứng dụng
<money> trân
<num> ngay
có <num>
dk
dẫn
g
lại
người
nhân
nội
thực
trong <num>
vnpt
dành
hôm
liên hệ
là
lý
voi
bộ
hang
hoi
tư
xác
đầu
định
cơ
danh
het
hiện
lien
mại
nap
online
<num> k
doi
hợp
khuyến mại
thành
tháng
thêm
viên
động
<money> vào
giá trị
mua
neu
thuê
cam
dien
mã
quyền
tu choi
việt
việt nam
bi
dong
my viettel
nếu
toàn
toán
ung
vay
<num> g
ai
hôm nay
hợp đồng
lai
nhap
nhật
riêng
st
thong bao
thuê bao
trong <time>
đổi
dịch vụ
game
gia han
mới
st <num>
thanh cong
zalo
đơn
<url> chi
anh
cung
cơ hội
internet
nhập
quốc
soan tc
trợ
đang
của quý
dân
giải
he
làm
ngày có
sau <num>
thang
tiep
tiếp
xe
xin
<num> giá
cap <url>
dau
du
hồ
ky dich
mai
money
nhắn tin
tiet lh
trình
để nhận
cho thue
chính
chỉ <money>
co hoi
ct
dv
dùng
gian
giá <money>
ho
kho
mở
ngân
nội mạng
thanh toan
trúng
trước
về
xac thuc
độ
<number> để
b
hành
kỳ
lượng
sản
the
thực hiện
trung
việc
<money> ngày
cac
cước gia
cảm
mỗi
ngày <num>
nhan ngay
nhà
qk
thanh toán
trực
để được
<url> cskh
chinh
cảm ơn
cầu
gioi
hình
hỗ
hỗ trợ
khach da
loi
lợi
moi thue
p
thoai
tuyển
áp
áp dụng
ơn
con
cập <url>
de nhan
khoan cua
khách đã
ma xac
mat
nhận ngay
quan
them
thuong
trả
ung dung
vi
vào tài
<money> ngay
<url> để
a
chia
ctkm
dụng my
hấp
hấp dẫn
khac
ký gói
lịch
my vnpt
mời
noi
này
thống
tin nhắn
tin trong
toi
trị giá
tặng quý
tốc
va nhan
yêu
đầu tư
đặc
<money> vao
chào
cập nhật
hướng
khi đăng
km
ky va
luc trong
may
on
soan dk
sơ
tay
thể
tất
tặng <num>
ve
vinaphone tặng
<point>
bo
chưa
cuộc
dành riêng
gioi han
hoac truy
hồ sơ
khi dang
khi nạp
lien he
luong
lên
mật
n
nhat
năm
phát
riêng cho
stk
tro
tử
vào stk
ví
y
yêu cầu
điện tử
đăng nhập
được sử
<money> tu
<number> de
bất
can
cccd
cảnh
cộng
dinh
giao dịch
gọi nhắn
h
hệ thống
lưu
lỡ
máy
ngày <date>
nâng
phat
thành công
thẻ nạp
tốc độ
từ <money>
điểm
<num> <number>
<num> hoac
<time> va
<url> lh
cam on
chương
chương trình
chủ
ctkm <url>
di
duyệt
gấp
huy
hướng dẫn
khi thue
khong gioi
khóa
mại được
mỗi ngày
nghe
qr
số điện
theo quy
thoi
tiktok
tin nhan
trong ngày
trên ứng
tác
tâm
tính
xác thực
để gọi
<money> <money>
<num> p
bam
bat
bấm
bằng
ca
chu
cá
công an
cả
cực
duy
gửi <number>
học
khách hàng
ky cuoc
kính
lỗi
mạng <num>
nghiệm
nhận được
nạp thẻ
quy định
sự
tang <num>
thong tin
thời
tranh
vao <url>
viettel money
<money> để
<number> <num>
bạn có
code
có ngay
dang nhap
de duoc
gb ngày
gói st
gốc
hưởng
khoản của
m
muc
một
mừng
ngoại
ngân hàng
nhân viên
quyen
quyền lợi
sacombank
sao
sap
stk <number>
tb vinaphone
thay
trải
trải nghiệm
vn
vong
zalo <number>
đã được
đãi <num>
<date> khuyến
<num> tháng
<url> cuoc
bảo mật
chia se
choi qc
click
co hieu
cùng
cảnh báo
dung lượng
dụng để
goi cuoc
hop
hãy
k gửi
kiem
kiểm
lúc
lần
mang
ngay <date>
nha
qc soan
thiet
thưởng
thức
tkc
trong vong
truyền
tế
tới
viettel tại
voucher
vừa
xử
xử lý
<num> để
<number> khi
app
ban da
biết
biệt
c
cho thuê
chuyến
dụng đến
em
facebook
ga
gb <num>
giai
giảm
ho tro
hoa
hạn sau
hội trúng
khi soan
khong chia
kiện
la <num>
lan
liệu
lương
mobile
nghệ
nghỉ
nâng cấp
t
tb tang
truoc
trên <number>
tổng
va gia
vong <time>
vị
vốn
á
đối
đừng
<money> tháng
<num> n
<url> vn
ban dang
bạn đã
cau
cmnd
co ngay
công nghệ
căn
de xac
dien thoai
g <num>
h <num>
han thanh
hiệu
hoc
hoi trung
hết dung
hệ <number>
kinh
kiểm tra
lien tiep
link <url>
liên kết
long vao
mời quý
nay <date>
nghị
nhất việt
nhận tiền
otp cua
phòng
rút
sap het
soạn <num>
thao
tinh
tri ân
trinh
tôi
tạm
tải
tối
vao tkc
viettel tb
vàng
xac nhan
youtube
ân
đặc biệt
độ cao
<num> h
<num> năm
<num> tai
<time> hết
bat ky
cam kết
chung
ct áp
cuoc goi
cục
d
danh rieng
du lịch
giúp
het han
hóa
hộ
khách vui
kênh
ký hợp
kẻo
luật
lớn
mức
neu khong
ngay <money>
ngay kẻo
ngoại mạng
nhan tin
nhan uu
nạp tiền
nếu không
phai
phẩm
rieng
sau <time>
soạn dk
tiền điện
trực tiếp
tìm
tích
tại nhà
tốt
vinaphone mạng
vinfast
vip
đa
đãi hấp
đông
địa
<money> vinaphone
<money> đồng
<num> <point>
<num> chi
<num> cuoc
<num> sao
<time> khi
bao của
bảo hiểm
bất động
chi <money>
cho tb
chua
chúc
chọn
cáo
có cơ
dan
den <num>
doanh
free
g tốt
giao dich
giải ngân
giới
giữ
hien thanh
hiểm
ho so
hoàn tất
hoặc truy
hạn theo
hủy
kh
khau
khác
khách quyền
ky ai
ly
man
mat khau
mẹ
nam và
nam á
nghiem
ngoai
người dân
nhiều
pháp
phí <num>
premium
qua tin
quyen loi
quốc tế
rieng cho
se ma
siêu
tb <num>
thi
tiện
trai
trai nghiem
trang
tất cả
tốt nhất
vao tai
vneid
và đông
vé
đây
đón
đóng
đông nam
đường
độc
động sản
<num> soạn
<num> vui
<number> mien
<url> khi
<url> moi
<url> soan
an toàn
bán
bỏ
cho quý
choi game
choi nhan
chuong
chuong trinh
chơi
chỉ cần
cung cap
cuộc gọi
data <num>
data tốc
diem
do cao
don
gần
gọi <num>
hữu
khong phai
khách <num>
kiem tra
ky goi
kẻo lỡ
la ma
luu
lệnh
mobile internet
nang
nap dau
ngan
ngay dich
nghiệp
phai ban
phải
qr nguoi
quyết
quà tặng
quốc gia
quỹ
sms
soạn st
tc gui
thiet bi
thêm ưu
tiep <num>
toan qr
toc
toc do
tp
truyền hình
trí
trị thẻ
tu ctkm
tuc
tuần
tết
tục
u
vien
viễn
vào ngày
xác minh
yeu
được hỗ
đến <time>
đến hết
để biết
để có
để xem
<money> khi
<money> tai
<num> hoặc
<number> <number>
<number> la
<point> viettel
<time> <num>
biet
bạn là
bộ công
chuyến du
chặn
cá nhân
cước chỉ
di động
dien vinfast
dung het
dành tặng
dễ
dụng cho
dự
gia cuoc
giới hạn
gặp
hoat
hom
hom nay
hot
huong
hạn mức
khach co
khach hang
khach sap
khg
không cần
kết nối
lo
lịch <num>
may man
moi ban
nap tien
ngay tai
ngày mai
ngày miễn
ngày đặc
nhóm
nhận ưu
nơi
nối
o
qua số
quang
san
sao trị
se bi
sẽ bị
sẽ được
số <number>
sở
sở hữu
tang ngay
thời gian
toan bo
toàn bộ
tren ung
trên my
trực tuyến
tuyến
tuyệt
tuyệt đối
tối đa
tổng đài
tự
v
vietinbank
vnpt <url>
vpbank
vì
xac minh
xin cam
xác nhận
xã
án
ý
đi
điều
đài
đơn hàng
địa chỉ
độc quyền
ơi
ơn quý
<num> có
<num> thang
<number> co
<number> cua
<time> <date>
ban co
bạn bị
bạn cần
bạn nhận
bản
chi can
cho bat
chúc mừng
cong lien
ct dành
cuc
căn cước
d <num>
dai cuoc
dao
data truy
duoi
duy nhất
dẫn khi
dụng trong
dừng
giam
gọi nội
hanh
hoan
hoạt
hết hạn
iphone
iphone <num>
ket
khach vui
khai
khoản vay
khuyen
khuyen mai
không giới
khẩn
kien
kiếm
ký tài
lan dau
liền
lua
lực
mka
mka <num>
mo
mã xác
mạng và
mọi
ngay <url>
ngày thêm
nhan <money>
nhan <num>
nhan them
nhầm
nhận quà
nhật thông
noi mang
năng
nước
nạp tại
otp cho
p cuộc
phát hiện
phút
phương
phạm
quá
quản
quản lý
ra
riêng quý
soan mka
sđt
tat
tb co
thay đổi
theo ngày
thoi gian
thả
thả ga
thắng
tien den
tiep tuc
tk sacombank
toàn dân
tren <url>
tru
tránh
trận
trọn
tuổi
tài sản
tính cước
tặng riêng
từ <date>
va <num>
vf
vf <num>
vietcombank
vinaphone dành
viễn thông
viện
vnpt money
vị trí
xin lỗi
xu
yeu cau
đánh
đại
đến <date>
đồng hành
ảnh
<money> cho
<money> dong
<num> chỉ
<num> và
<number> cskh
<number> gặp
<number> hieu
<number> so
<qc> tặng
<time> cho
<time> de
<url> hoặc
ban soan
biệt nạp
bo qua
bưu
bảng
bị khóa
can cccd
chip
chiết
chiết khấu
chu kỳ
chuc
chuẩn
chăm
chăm sóc
chấp
chống
con lai
ctv
cty
các gói
các ưu
cách
cước <money>
cước theo
cập my
cộng <money>
của viettel
da dang
da duoc
dac
danh cho
dat
de huy
de tranh
doi mat
duoc ung
dành cho
dưỡng
dịp
gia ctkm
gia đình
giá gốc
giúp em
gần nhất
hay
he thong
het soan
hoàn lại
hoàn trả
hàng ngày
hình thức
hưởng ứng
hết chu
hội viên
karaoke
khoản ngân
khuyenmai
khuyenmai <url>
khách ưu
khấu
khẩn cấp
kich
kich hoat
km sử
kính mời
la <number>
long khong
luu luong
làm việc
lãi
lên tới
lượng tính
lớn mỗi
lỡ cước
momo
mong
mung
myvnpt
mình
mới nhất
ngay <number>
ngay cskh
ngay để
ngoai mang
nguoi khac
ngày chuyến
ngày để
nhan <number>
nhung
ninh
noi dung
nạp từ
nạp vào
nếu có
phim
phu
phuc
phí bảo
phản
plus
quay
quá hạn
sacombank nguoi
sau khi
se duoc
sms nội
sàn
sách
sóc
sự kiện
tam
tap
tb gói
tb nhan
them <num>
thoa
thuc otp
thuận
tháng <num>
thân
thêm <num>
thụ
tiết liên
tiền km
tren thiet
trúng lớn
trúng thưởng
trị khi
tt
tu dong
tài liệu
tên
tích cực
tín
tương
tốn
từ <num>
vn cskh
và nhận
ví điện
xã hội
đình
được hướng
đấu
đặt
đến <money>
ạ
<money> <url>
<money> không
<num> ma
<num> tu
<number> hoac
<number> soạn
<time> mien
<time> ngày
<url> soạn
am
anh chị
bam goi
ban la
bidv
bkhcn
bl
bài
báo từ
bên
bạn hoàn
bạn mong
cap nhat
cccd tra
chat
chiến
chuyên
chuyển nhầm
chị
chức
co <num>
cung cấp
có thể
cả thẻ
cố
cổ
cổng
cứu
data xem
de kiem
de thuc
den <money>
dien tu
doanh nghiệp
doi khong
dung den
dung luong
dung tai
dàng
dễ dàng
dụng dịch
dừng truy
em cảm
game tai
gia tri
giao thông
gop
góp
gắn
gọi <number>
gọi ngay
gọi điện
han muc
hap
hap dan
he <number>
hiểu
hiệu lực
hnay
hotline
hoặc đến
hàng của
hồi
hồng
is
khi tham
khoan chinh
khu
khách nhận
khấu <num>
km <money>
ky online
ky tai
kính gửi
ký kết
len
lieu
liên quan
long dang
long thanh
long truy
lòng liên
lúc <time>
lượt
lạ
lại vào
lỗi tôi
mai <date>
money <url>
mong bạn
mot
n gửi
nap the
nay voi
nen
ngan hang
nghi
nghỉ dưỡng
ngày chi
ngày gia
ngày đăng
nhan nay
nhan vien
nhanh nhất
nhap ma
nhap tren
nhuận
nhánh
nhất hoặc
nhầm <money>
nhận thông
nội dung
online voi
oto
phan
phat hien
phong
phòng chống
phú
phụ
pro
quà <money>
sau km
se het
sua
sát
sản phẩm
sảnh
số tài
tai app
tb danh
tb thue
thiết
thoại <number>
thu nhập
thuế
thông minh
thông tư
thể thao
thủ
thứ
tieng
tin chi
tiếp tục
to
toán phí
tpbank
tra gop
trong hôm
truc
trước <time>
trận đấu
trị tất
trọng cảm
tt bkhcn
tuong
tuyet
tuyet doi
tôi vừa
tạo
tốn data
tổ
tới <num>
từ ngày
tỷ
vay nhanh
video
viet
vietnam
viettel để
vinaphone plus
voi viettel
vòng
vấn
vừa chuyển
website
x
xe máy
đãi giảm
đêm
được tin
được tặng
đề
đề nghị
để xác
để đăng
ơn nhiều
<date> theo
<money> chi
<money> de
<money> liên
<money> nap
<money> đến
<num> b
<num> pro
<num> quà
<num> tiền
<num> trên
<num> tối
<num> việt
<number> chi
<number> miễn
<number> mr
<number> nhánh
<number> tran
<number> tại
<qc> vay
<time> <money>
<time> ngay
ae
agribank
b <num>
ba
bank
biết thêm
bên em
băng
bưu điện
bảng giá
bảo vệ
bấm gọi
bỏ qua
c <num>
cap ma
cho nguoi
chuyên gia
chào mừng
chí
chí minh
chính sách
chúng
chúng tôi
chỉ từ
chứa
chữ
combo
ctlh
ctlh <number>
cuu
cuộc nội
còn
công việc
cđt
cđt chiết
cơ quan
cước phí
cược
cần tuyển
của b
cửa
cửa hàng
dai <num>
dai dang
day
de tham
den <time>
do <num>
don hang
dong ve
duyệt vui
dv <money>
dân tích
dư
dụng nội
e
em là
free <url>
galaxy
gd
gia <money>
giai tri
giá vị
giáo
giảm giá
giản
gop den
gói mobile
góp vốn
gắn chip
gọi ngoại
gốc cđt
hat
hien tai
hiểm khoản
hop dong
hóa đơn
hạn khi
hồ chí
hủy gia
j
karaoke khong
ke
khach khong
khach la
khach se
khao
khi hết
khoa
khoi
khong cung
khoản chi
khuyến cáo
khách lh
không sẽ
không thẩm
không tốn
khởi
ki
ky thanh
kích
kích hoạt
ký gia
ký số
kịp
kịp thời
la <money>
lai suat
lich
link de
link để
luyen
là <number>
lệ
lời
lợi nhuận
lừa
lừa đảo
ma nay
moi quy
mr
mua <num>
mã này
mạng miễn
mặt
mẹ chuyển
mục
nen tang
ngay co
ngay ưu
ngày chỉ
ngày cskh
ngày ct
ngày hôm
ngày lh
nhan duoc
nhan thong
nhan tien
nhap vui
nhieu
nhánh <num>
nhân dân
nhé
nhất hôm
nhận bảng
nhận việc
những
nói
nộp
nợ
online tại
oto dien
p ngoại
phi <money>
phi <num>
phiền
pháp luật
phản hồi
phần
qua my
quà tri
quân
quét
rinh
shop
shopee
sim
so dien
soan tin
soạn tin
spam
suat
suat uu
sản giá
sắp
tay chi
tha
thang lai
thao tác
thich
thành viên
thác
thần
thẩm
thẩm định
thẻ online
thứ <num>
tien dien
tieng anh
tieu
tin dung
tiêu
tiến
tiết khuyenmai
toi <money>
tra cuu
tra ưu
tránh bị
tuyen
tín dụng
tư <num>
tư vấn
tổ chức
tục sử
u <num>
va choi
van
vao link
vao luc
vay <money>
ve tay
vi phạm
vib
viettel khi
vinfast vf
voi <money>
voi bat
vua
và đăng
vô
vận
vệ
với giá
wifi
x <num>
xa
xanh
xin chào
xu ly
your
đa <money>
đang sử
đg
đã thực
đã đồng
đó
đơn giản
đảm
đảo
đặc quyền
đến <num>
để cập
để giải
để kiểm
định <num>
định người
đổi điểm
ơi con
<date> <time>
<date> chi
<date> cskh
<money> có
<money> thang
<money> vui
<money> đã
<num> bấm
<num> cho
<num> co
<num> cước
<num> gia
<num> gói
<num> khi
<num> license
<num> mỗi
<num> tuổi
<num> vietnam
<num> voucher
<num> vào
<num> đăng
<number> của
<number> dang
<number> gói
<number> gửi
<number> là
<number> ngay
<number> sacombank
<number> từ
<number> vao
<number> vui
<tb> cmnd
<tb> toàn
<time> co
<time> goi
<time> hôm
<time> khong
<time> thoai
<url> <url>
<url> ct
<url> từ
<url> va
acb
airtime
am <num>
ap
ap dung
atm
ban se
bay
bi khac
bi kia
biên
bàn
báo bảo
bình
bấm phím
bằng hình
bỏ lỡ
cao sử
cap otp
cc
cc cccd
chan
chia sẻ
chinh cua
chiều
cho mẹ
chu ky
chuc mung
chuyển đổi
chính thức
chóng
chữ ký
cmnd sđt
cmnd đăng
cn
code <money>
cong goi
cp
cu
cua viettel
cua vinaphone
cuối
còn lại
cúp
cước để
cần cmnd
cần thanh
cọc
cộng đồng
dac biet
dang duoc
danh gia
data toc
data tại
dau nhan
de sua
di chuyển
dia
dia chi
dieu
doi diem
du lieu
duc
duoc dang
duoc tru
dấu
dấu hiệu
dịch viettel
dụng từ
dụng vneid
esports
evo
gametp
gamev
gamev <num>
giao hàng
giao thong
giá cước
giác
giờ
goi <num>
goi mobile
gpy
gpy gui
gs
gs <num>
gói v
gấp trong
gọi zalo
gửi lại
gửi quý
gửi tặng
hcm
hen
het luu
hien nap
hinh
hoa hồng
hoac thoat
hoan tat
hoc tap
hoàn thành
hàng tại
hành động
hòa
hòa mạng
hạn sẽ
hết <date>
hết hiệu
học phí
hời
hợp tác
in
k đã
khac neu
khau hoac
khi thực
khoi thiet
khong thuc
khoản nhận
khoản viễn
khung
khách sạn
khách sẽ
