You are writing the initial weights of a small **compositional** neural-network text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt and submitting your reply: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

Vietnamese social media comments. Class 'clean': neither offensive nor hateful; 'offensive': insulting, abusive or profane language without a targeted hateful attack; 'hate': language that attacks or demeans a targeted person or group.

Classes, in output order: `clean`, `offensive`, `hate`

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
    "bias": {"clean": 0.0, "offensive": 0.0, "hate": 0.0},
    "weights": {"clean": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "offensive": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "hate": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
  }
}
```

## Vocabulary (2000 terms, most frequent first)

là
có
<num>
mà
cho
đi
này
thì
anh
của
con
rồi
cái
quá
như
người
không
ko
làm
gì
cũng
nói
nó
em
thầy
lại
k
còn
ra
ơi
hay
phải
nào
thế
sao
ông
mình
ở
ai
thôi
để
đó
nguyễn
và
đâu
bạn
được
vậy
mới
nghe
biết
chứ
chị
nhà
v
thấy
cô
về
luôn
mấy
a
nhưng
lên
với
bị
ba
các
đc
đây
ăn
nha
à
nước
xin
trần
chỉ
ạ
thật
dân
xem
cả
lắm
đã
tiền
nữa
minh
ta
vào
đẹp
nhé
thằng
hết
nhiều
nam
nên
chưa
mẹ
qua
chi
giờ
nhìn
từ
đúng
hơn
tôi
t
chửi
e
đấy
khi
vl
vẫn
việt
học
nay
yêu
sống
abe
ý
trong
đến
rất
cười
phục
muốn
chết
độ
công
sự
một
sẽ
đang
đầu
chắc
thương
trung
khác
năm
bác
vì
thuyết
bảo
m
đéo
cực
hoàng
mày
chúng
vô
thích
vn
những
thành
ngày
tao
mặt
cứ
r
vui
mua
chuyện
thuyết phục
bao
thanh
lúc
chơi
cách
nè
cao
linh
sau
bọn
dần
giống
sinh
việt nam
toàn
do
chó
văn
bài
ngu
hiếu
coi
tự
kì
bà
nhất
quan
ad
nhân
đừng
quốc
thể
an
hài
ng
nhau
nghĩ
đồng
mọi
ngọc
cần
hình
tâm
<num> <num>
trang
fan
hả
lý
mất
ấy
cảm
dễ
gia
theo
trên
vs
bán
hiểu
lê
ghê
j
nhận
phạm
trước
phát
bằng
tui
chúc
tin
chính
xong
ảnh
câu
hợp
tới
bên
sợ
ae
lần
cùng
bố
dịch
nhỉ
trời
tiên
á
đường
nhớ
tay
co
cực kì
hàng
trần dần
buồn
hoa
tưởng
bộ
dc
già
thị
trai
bắt
động
bệnh
ngoài
chất
giáo
mong
bình
cố
mai
tình
nếu
ma
đất
người ta
quả
tốt
hà
thức
mỹ
số
ok
vàng
hỏi
vừa
tính
hôm
má
thu
ca
chuẩn
chả
đứa
kiểu
video
bỏ
kia
nhật
tên
vãi
mang
việc
bây
thời
tại
chủ
thứ
lồn
like
lấy
nhung
vũ
chậm
cơ
nguyen
thực
báo
sang
bản
du
hơi
kì thuyết
la
mạnh
đời
họ
phương
chịu
minh hiếu
đánh
h
kinh
mọi người
giới
nghiệp
lời
mỗi
tụi
xe
các bạn
oi
quang
đức
bay
hộ
lâu
tộc
lo
tùng
giải
tài
ly
vẻ
cmt
tiếng
di
thi
dễ thương
may
thay
đáng
đồ
khánh
bé
cộng
cứng
thêm
giàu
hải
lam
nhạc
nhanh
tết
c
cá
nói chuyện
đọc
ơn
chú
gái
gọi
mắt
sai
sản
đm
đạo
haha
duy
trường
chán
mặc
huy
ngủ
đăng
lương
hồ
đình
noi
quyền
thần
tri
trọng
b
chu
làm gì
thông
trend
trưởng
lòng
trẻ
phan
sức
thái
tối
án
phim
tiếp
vụ
đây là
đại
idol
kỳ
quần
viên
cà
hiện
tr
trả
fan cứng
kênh
nổi
so
tuổi
tư
tội
liên
tham
thiên
cháu
<num> k
cầu
huyền
hãy
lí
loại
lỗi
thầy ơi
cc
sói
nghỉ
ngồi
nhiên
thường
danh
no
có thể
dùng
tìm
tóc
anh em
bóng
lũ
ngay
chung
chào
có <num>
dung
đủ
ngta
to
đẹp trai
giá
ko có
lãnh
định
như vậy
thân
lớn
chẳng
cái này
duyên
hội
khỏe
khổ
kết
máy
mừng
sống chậm
y
nghĩa
này là
điều
đưa
đề
bắn
gà
hành
l
thảo
ủa
chỗ
mồm
xa
ý thức
sĩ
anh độ
cua
kiếm
nghèo
quân
cuối
hai
phúc
tú
vài
cha
dám
giúp
hồi
khó
kêu
trình
gần
nhỏ
vấn
cuộc
kìa
mãi
sáng
tất
anh ơi
chạy
gặp
lol
tai
thắng
tran
triệu
tăng
đ
đảng
chân
ha
không có
khẩu
ngon
não
nội
tiên tri
xin video
<num> tr
cách ly
long
phong
xuất
đổi
chỉ có
tháng
điểm
có tiền
máu
nc
tập
bò
vcl
áo
ít
đóng
bây giờ
cáo
mo
tức
cai
nào cũng
thiếu
chế
dù
lịch
thiệt
thua
tí
ô
chúng nó
cơm
dương
giả
khỏi
love
quay
viết
đều
ủng
clip
cấp
lan
link
lực
tạo
<num> năm
cho em
cũng có
giang
hiệu
i
kim
thủ
trị
tế
vay
xuống
đôi
đúng là
ủng hộ
chống
d
diễn
gian
hoài
kkk
stream
tổ
võ
đất nước
đỡ
cảm ơn
da
sớm
thế giới
đó là
cung
cái gì
là con
mắc
phản
thế nào
tinh
tuấn
đạt
biệt
dạy
lai
page
vi
đàn
ở đâu
hậu
lớp
thử
ông già
đá
bao giờ
dơ
fb
gì mà
như thế
nơi
z
bắc
có ai
giáo án
hạnh
khá
lun
miền
sắp
ban
gửi
hát
khịa
miệng
mn
quỳnh
xuân
đứng
ở nhà
châu
có vẻ
dm
giỏi
không biết
này thì
o
thật sự
trí
xạo
đau
biểu
bất
hôm nay
hồng
luật
nhờ
sư
tôm
yên
ơ
ak
game
học sinh
kể
nhiễm
nhà nước
quảng
tiến
chúng ta
cây
de
nghiệm
quê
roi
đoàn
đâu mà
chị ba
chụp
cực kỳ
là người
my
nguyên
nữ
thiện
thương quá
tộc trưởng
anh ba
bữa
chí
k có
kg
thế này
vọng
dep
hóa
hại
kiến
nhu
riêng
suy
thực sự
trò
tàu
ôi
địt
cô minh
hay quá
là <num>
mixi
mạng
mấy đứa
thầy ba
vật
xinh
xưa
đen
đào
cho nó
chúc mừng
chờ
con này
càng
của thầy
hi
không phải
mệt
n
nhiêu
sơn
top
đợi
hương
khoe
live
rõ
said
sủa
vợ
độc
ổng
chữa
hoang
ib
iu
kệ
lân
nguoi
nhưng lại
nằm
phẩm
tây
tục
tử
đê
anh tôi
bi
bớt
chuyển
cánh
cờ
dan
phá
team
toang
tượng
tỷ
xin lỗi
bài này
gi
giọng
gọi là
hạ
hợp lý
ko biết
những người
phân
thoại
thuốc
tù
đeo
chia
chui
hóng
im
năng
phần
tất cả
đem
đông
ỉa
giấy
lao
ngô
xã
đỏ
các ông
khi nào
mấy thằng
phạt
quảng cáo
trc
trinh
tấu
chuyên
cu
của mình
khai
lon
lãnh đạo
me
nhá
phòng
răng
thư
tien
đội
ai cũng
bao nhiêu
bạn ơi
con người
cảnh
cắt
cụ
cứu
dưới
dị
gia đình
mì
người khác
nhe
nhi
s
sắc
tấu hài
xấu
đối
ah
biến
cao bằng
của anh
hưng
luận
lưu
lẽ
như này
thất
tác
vinh
chiến
cs
dụng
hieu
mở
này có
phí
vui vẻ
ưi
chấp
chậm thôi
chức
con chó
có gì
cầm
hoá
lào
phản động
vc
điên
chồng
có cái
gì cũng
hẳn
jack
lây
nhập
tầm
âm
đập
đặt
<num> cái
cho con
cướp
cố gắng
cố lên
gắng
kỳ thuyết
lợi
mùa
trở
tu
xàm
xác
éo
óc
<phone>
chữ
cà khịa
dạo
hàn
hùng
nuôi
siêu
the
thì sao
truyền
xã hội
đỉnh
đỗ
ở đây
<num> người
biển
giữ
khóc
mấy ông
nước ngoài
nặng
phải là
toán
tùng sói
tặng
vệ
xúc
yến
địa
bê
cưng
diện
hay lắm
ko phải
nói gì
quen
tha
ông này
điện
bả
cay
chút
chỉ là
khoa
kiều
làm sao
lóc
lạ
nguyễn thị
nhục
nó là
nó lại
pháp
thì có
thì phải
trâu
xây
a độ
bùi
chúng mày
chị ơi
corona
cô ơi
dài
giao
gáy
huỳnh
liền
làng
lâm
lỗ
mèo
nạn
phép
phùng
phụ
sam
trốn
tuần
uống
vậy mà
ý kiến
chuẩn bị
các bác
cánh hoa
có phải
cũng là
dấu
giác
hào
suy nghĩ
thời gian
trụ
tuyệt
tỉnh
đòi
bt
bàn
cổ
cửa
dành
dẫn
ghép
hiệp
ho
hong
khách
khùng
là cái
là gì
mê
niên
ong
thánh
thôi chứ
thận
tiệp
ông trần
a ơi
bánh
chu cà
con mẹ
cuộc sống
cường
ghét
là một
moi
mẹ nó
pham
susan
thịt
tiểu
trăm
tịch
về vn
xanh
đi học
đêm
đơn
đẹp quá
bh
bn
bút
cho mình
cà mo
cậu
hihi
hiểm
hợp lí
lừa
mat
nghi
quên
sát
thế là
toi
trông
tân
xử
đặng
cho người
hoặc
là có
người dân
nhưng mà
nhẹ
quan tâm
suốt
sếp
thuế
tim
trái
tự nhiên
atm
cho anh
chương
có người
du lịch
góp
i love
khong
lá
lạc
mộ
nghị
nhà tiên
nhũng
nói đúng
quý
rồi mà
sài
sách
tung
vo
add
be
bụng
chai
chi ba
công an
cũng phải
cộng sản
cứt
dao
ghi
hoàn
kh
khẩu trang
lập
lệ
mà còn
nghe có
ngộ
ninh
quá trời
sa
súng
sức khỏe
sử
thoi
thì nó
từng
viện
vân
vấn đề
you
ác
đa
<num> lần
<num> triệu
_
chục
cũng không
dlv
hướng
kéo
le
mà nói
thanh niên
thui
thì cũng
tỏ
voi
vu
đổ
bạc
bậy
củ
của người
dòng
giữa
hư
láo
lúc này
lộ
mà có
người có
nha thầy
nọ
p
rằng
sâu
tham nhũng
thà
thằng ad
tiêu
vy
wa
xỉu
đinh
chiếc
chị em
cẩn
dậy
hữu
khoẻ
kk
kkkk
kế
kịp
liên quan
mơ
nguy
ngân
nhin
nhầm
nó cũng
oke
rút
thề
táo
tụi nó
vàng ngọc
vùng
xét
đít
đô
cam
căng
du chu
hông
hệ
nua
nó đi
năm nay
rẻ
thiên đường
thủy
triển
trung quốc
trúc
trắng
tướng
viet
view
ánh
đi đâu
địt mẹ
đụ
<num> ngày
anh trung
bro
cho e
chứ không
chứng
cl
cẩn thận
dũng
dự
from
gây
gì vậy
kiểm
làm việc
mà ko
mấy cái
ngầu
nợ
phú
quyết
thú
tấn
tối nay
va
vị
yêu cô
đoạn
đầy
đẳng
ở vn
anh ạ
bán hàng
ca sĩ
cho các
chua
chưa có
có ý
dang
em xin
gió
heo
hà nội
hưởng
hồn
k biết
lúc nào
lại là
lộc
mv
mũi
ngoại
sân
sạch
thành công
thơ
thơm
thằng nào
trách
trợ
xài
đi làm
đế
địch
đừng có
<num> con
aba
ba vàng
bởi
cao lãnh
chậm lại
cái mặt
cô ba
cộng đồng
dau
facebook
giảm
giết
k phải
lm
lành
lượng
màu
ng ta
nghệ
như <num>
nó có
nút
nổ
rùi
trúng
trương
trận
tuân
tương
van
yêu thầy
đám
ổn
bình thường
chê
chắn
chừng
cmn
con gái
của nó
hay là
hút
hằng
khắc
loan
lại có
nhieu
nhiều người
như con
phai
phi
phân biệt
quy
rất thuyết
sao mà
sông
that
thuong
thượng
thịnh
troi
tránh
đó mà
chiều
cho dân
có nhiều
công nhận
day
dáng
dâm
dân tộc
dạ
gì đâu
hk
hết rồi
kém
kẻ
là ai
là do
lông
múa
mời
nguy hiểm
như cái
ntn
nát
nói là
phát triển
phủ
sela
thai
thiết
thả
thắm
thế mà
tiếc
tra
tô
vang
vẫn là
yếu
đái
đặc
chương trình
con linh
các em
cái lồn
hay sao
hello
hn
hô
li
loạn
mình là
mô
môi
mới biết
ngoc
ngược
nhìn mặt
pha
sau này
sánh
tam
thế thì
tranh
vũ trụ
về nhà
with
đéo gì
đùa
đúng rồi
biet
binh
chỉ cần
của em
của ông
dữ
hình như
iphone
khẩu nghiệp
loz
lại đi
lộn
mk
máy bay
mù
mốt
nhắc
ny
năm mới
nổi tiếng
phước
phải đi
su
số <num>
sờ
sửa
sữa
thầy giáo
trùng
tại sao
tả
virus
đi du
đàn ông
đón
bày
bảo vệ
bờ
chim
cho xin
chị <num>
cm
con trai
cũng ko
cẩm
danh hài
em cũng
giọt
gốc
in
không thể
khúc
kiếm tiền
miếng
miễn
mà vẫn
mái
mùi
nga
nghe nói
nguyễn thanh
nguyễn trọng
ngàn
ngày xưa
người việt
nhiệm
nỗi
phố
ra là
sau khi
sinh ra
sở
thâm
thằng này
thống
tiết
trịnh
trộm
tỉ
từ từ
ui
vòng
vậy là
xịn
đâu có
bo
bây h
chuyen
chắc chắn
chặt
chứ ko
con bò
cặc
của chị
dat
doanh
du học
duoc
hoi
hôm qua
k <num>
kinh nghiệm
kiện
miền tây
ms
muộn
mà k
mẫu
nao
ngôn
nhìu
này nó
so sánh
thang
thoát
thuê
thôi mà
tổng
tự hào
xuất sắc
đà
đéo có
đấu
đề nghị
<num> h
bà này
bác dần
bản thân
chế độ
chết mẹ
chị đẹp
cá lóc
cát
câu chuyện
cảm thấy
dính
dùm
dấu bé
hiến
huyền thoại
hàn quốc
hạnh phúc
kho
khung
khí
không được
liệu
love you
lạy
lớp du
manh
mà không
mấy anh
mấy con
nge
nghề
ngu như
page này
phải có
phật
quá cô
quá thầy
rảnh
rừng
sena
si
ty
tích
tận
tớ
vd
ve
vô địch
vời
đi thầy
đài
ước
ao
ba gà
banh
chính trị
chúng tôi
cmnr
cute
cx
có một
cũng được
cơ mà
dây
dạo này
giày
gì nữa
hỏng
khen
khôn
kinh tế
kính
ký
luôn á
luôn đi
mi
mình cũng
môn
mới thấy
nghe rất
nguồn
nhân dân
như chó
non
nước mắt
phút
quá mà
quá đi
rất nhiều
sẵn
sẻ
thúy
thầy <num>
thứ <num>
top <num>
trà
tường
ái
đàn bà
<num> tỷ
bá
bã
béo
bê đê
chi oi
chém
chủ tịch
cty
cưới
cục
của cô
dục
hoàng đế
huyền khánh
hân
khu
khánh phùng
lôi
mà cũng
mà thôi
mà ăn
méo
mất dạy
mới là
nguyễn hoàng
này mà
nói chung
nóng
phía
soi
song
thuật
thì lại
trẻ trâu
tạ
tốn
vượt
with love
x
xạo lồn
xứ
ích
ông ạ
đã có
đảo
<num> là
<num> thì
ai lớp
bac
biết là
bé ba
chính quyền
chảy
chấp nhận
chọn
chỗ nào
covid
cua hoàng
còn gì
có duyên
cả <num>
cầu giấy
dư
dựng
gai
giang hồ
giám
giống như
hot
khô
không hay
kiểu gì
kiểu này
kết quả
kỷ
linh cá
là sao
lão
lý nhưng
lắm rồi
lợn
mc
mà cứ
mà nó
mưa
mỏ
nghìn
nguyễn văn
nuoc
nói như
năm <num>
nền
ra đường
súc
thối
tran dan
tuyên
tàn
tý
vâng
văn hóa
vẫn còn
về việt
xét nghiệm
yên tâm
áp
í
úc
đam
đi chơi
đâu ra
đây mà
đú
đẻ
<num> rồi
<url>
abe ơi
admin
anh có
buổi
bạn có
chi dep
chị trang
clear
clm
cô quá
cắn
dẹp
gio
giật
gòn
hahaha
hay gì
hiền
hy
học trò
len
loc
luon
lễ
lỡ
ne
nhất là
ns
núi
nầy
phát biểu
phết
que
quá chị
quái
quản
riết
rồi đó
sài gòn
sướng
sản phẩm
sống nhanh
thuộc
thích thì
tq
trend này
trước khi
trời ơi
tuyển
tấc
từ thiện
vkl
vv
về nước
xì
ông ơi
đi anh
đi rồi
đoán
đéo phải
<num> thằng
a tôi
an toàn
b <num>
bú
can
cá nhân
các anh
cám
có làm
có những
cô dễ
cũng chỉ
củng
dì
gì thì
gì để
hoan
huhu
kiên
kiệt
ko đc
là đúng
lâu rồi
lưng
muôn
mã
mẹ mày
mới có
nghiêm
ngoan
nhan
nhiêng
nhiều quá
nứng
nửa
phê
phóng
quan trọng
qá
rơi
rộng
share
sub
sẽ có
thay đổi
thèm
thì ko
thôi các
thấy cái
thể hiện
trừ
tuyệt vời
tấm
xóa
ăn cơm
ở việt
ai biết
anh <num>
ba ơi
bà con
bác sĩ
bô
bù
băng
bẩn
bị nhiễm
bọn nó
chay
chet
chuột
chị này
chứ đâu
có con
có khác
cũ
cũng biết
cũng thấy
cương
cười muốn
cười ỉa
cả nhà
cấm
của con
của các
dai
giọt nước
gánh
gì đó
hả thầy
hộp
không thấy
là phải
lượt
lần đầu
man
mot
mà là
mình thì
mến
ngạt
nhưng vẫn
nhịn
này chắc
này ko
nông
phán
phỏng
ra ngoài
refund
ruột
râu
sói said
sự thật
tan
tham gia
thêm <num>
thì bị
thì làm
thì mình
thùy
tri vũ
tín
tương lai
vô lý
văn hoá
xl
youtube
đi ăn
đáng yêu
đéo biết
được anh
đạo đức
đậu
đẹp hơn
anh ưi
atm cao
bài trước
bán nước
bức
cc gì
chả có
cuoi
cuối cùng
câu nói
còn <num>
cùng nhau
cũng bị
