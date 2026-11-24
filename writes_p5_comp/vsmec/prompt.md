You are writing the initial weights of a small **compositional** neural-network text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt and submitting your reply: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

Vietnamese social media comments classified by the emotion expressed. 'enjoyment' means pleasure or amusement; 'sadness', sorrow or disappointment; 'anger', irritation or rage; 'fear', anxiety or alarm; 'disgust', revulsion or strong aversion; 'surprise', astonishment at the unexpected; 'other', no identifiable emotion from these six.

Classes, in output order: `enjoyment`, `sadness`, `anger`, `fear`, `disgust`, `surprise`, `other`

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
    "bias": {"enjoyment": 0.0, "sadness": 0.0, "anger": 0.0, "fear": 0.0, "disgust": 0.0, "surprise": 0.0, "other": 0.0},
    "weights": {"enjoyment": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "sadness": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "anger": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "fear": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "disgust": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "surprise": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "other": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
  }
}
```

## Vocabulary (2000 terms, most frequent first)

không
là
có
mà
tao
này
đi
thì
<num>
rồi
người
nó
con
per
cái
cho
được
gì
cũng
như
quá
lại
thế
làm
mình
ra
của
còn
nào
thấy
mày
phải
vãi
vậy
thôi
sao
em
yêu
mấy
mẹ
luôn
và
để
đó
anh
biết
đã
cả
hay
chứ
nhìn
thật
nói
bị
giờ
với
đéo
nhà
nhưng
ai
xem
chỉ
mới
bạn
ăn
đâu
nữa
thằng
ngày
khi
mặt
vào
đến
lắm
ta
lên
một
vẫn
về
hết
sợ
chưa
cười
nhiều
hơn
ở
nên
ông
năm
sẽ
lần
học
mất
vì
đây
muốn
trong
đấy
phim
cứ
xong
bao
những
đúng
chuyện
tình
đáng
nhỉ
cảm
lúc
thương
buồn
ý
đứa
chắc
các
thích
nhất
tiền
tôi
đầu
đẹp
nhớ
sau
à
thể
bà
gặp
công
chúng
ấy
từ
gái
nhau
đang
người ta
đời
nhé
đừng
bố
chết
nước
tay
nghĩ
trai
khác
nghe
bọn
chó
xe
trước
vui
dume
qua
rất
toàn
không có
quan
kiểu
ngu
bé
bình
bỏ
lòng
v
cần
mua
nay
chơi
câu
sống
chị
sự
hình
tưởng
cô
hồi
đường
chả
bắt
dễ
hiểu
nhỏ
tốt
đau
bảo
tới
vợ
lấy
thời
chạy
tâm
coi
mắt
nhận
tin
mỗi
tự
việc
ghê
không biết
sinh
tuổi
vô
đồng
kinh
như thế
trời
động
bao giờ
giống
ngồi
bài
cùng
lol
người yêu
t
thứ
kia
thân
cơ
ơi
bằng
hôm
ảnh
cuộc
vừa
họ
tính
bán
hàng
hạnh
nè
bộ
chủ
khóc
kết
nghiệp
quả
thành
tội
xưa
định
đọc
ạ
má
tao không
nhân
nếu
tại
video
lớn
bây
khó
nha
quay
theo
chửi
cuối
có người
làm gì
như vậy
nuôi
trẻ
trọng
<num> năm
có thể
gia
hỏi
nam
phát
sai
lũ
lớp
điện
đánh
chân
hành
mọi
xin
đáng yêu
dân
không phải
ngay
nào cũng
tao cũng
thức
bất
huhu
khổ
ngoài
xuống
bác
cao
thế này
trên
cái này
dễ thương
haha
mong
tiếng
từng
cưng
gọi
mà không
đồ
có <num>
cơm
lâu
mẹ nó
thêm
thường
thế nào
việt
ba
chia
chỗ
con gái
giáo
phúc
cách
hạnh phúc
chẳng
loại
tháng
tình yêu
bên
chịu
con mẹ
con trai
cũng có
đm
chuẩn
cắt
dạy
hả
hội
ngày xưa
nấu
phạt
thu
đi học
đất
bây giờ
cây
có ai
cảnh
hiểm
mai
thanh
xinh
điều
cái gì
dù
luận
lực
mệt
người khác
nhanh
nói chuyện
sáng
tài
viên
chúng mày
chồng
câu chuyện
cụ
may
ngáo
ngủ
nổi
đúng là
đỗ
cho nó
lồn
mấy con
phim này
trường
việt nam
vụ
đoạn
đây là
đủ
<num> lần
bản
chính
dám
là tao
nhiêu
tóc
đó là
bao nhiêu
cha
chán
chất
cấp
già
giận
ma
mưa
mỗi lần
ngon
nguy
như tao
quan trọng
thiệt
ơn
bình luận
bếp
chi
chúng nó
cố
cổ
ghét
giới
gần
hôn
mãi
mèo
thơ
thần
trung
ác
đồng nghiệp
đứng
crush
cầu
do
dí
dụng
giá
hơi
mạnh
mặc
nghĩa
nguy hiểm
nguyên
nhện
tập
xấu
ý thức
các bạn
cũng không
gia đình
hãy
mấy đứa
mồm
ngỗng
não
nỗi
thực
tìm
tụi
vài
xa
ôi
đàn
đình
đơn
đại
đều
ước
bánh
c
chúc
của tao
giải
kể
lời
mấy thằng
quần
tao thì
tù
viết
xử
điên
đôi
chung
cháu
chỉ có
cuộc sống
dọn
giết
hiện
kêu
mắc
như này
những người
súc
thay
thoại
trò
tuổi thơ
y
á
chụp
cảm thấy
giác
hồn
là <num>
là con
lỗi
mang
tao thấy
thi
tim
tiếc
vàng
văn
vẻ
vị
điểm
đâu mà
con người
cảm giác
hai
k
không thể
không được
phòng
số
sớm
thế là
thề
to
trí
tuyệt
tạo
tất
ám
áo
ý nghĩa
độ
bệnh
chứ không
con này
diễn
giả
gì cũng
gì mà
hài
kkk
lo
lý
mấy cái
này không
nằm
quyết
sấp
sức
thế giới
tr
xem lại
đưa
đổ
đỡ
chú
chỉ là
cực
dài
dị
là người
là nó
nhà tao
nhảy
nơi
quan tâm
quên
sang
sấp mặt
tao đi
trái
tất cả
tỏ
vật
<num> tr
an
bữa
cho tao
chúng ta
chờ
cái kết
có gì
cửa
dùng
hãm
không còn
minh
ngang
ngờ
nhất là
nhẹ
này thì
nó không
nó lại
phí
phụ
quen
rồi mà
thôi mà
thằng nào
tiếp
trông
trả
tên
xác
yên
đá
đéo gì
đăng
đợi
<num> cái
bài này
báo
bình thường
bẩn
bộ phim
chỉ cần
càng
còn không
cũng được
cắn
khi nào
kiến
liên
mất dạy
mọi người
n
nhạc
nhắn
năng
pháp
suốt
tai
thôi chứ
thịt
tế
ông bà
đi làm
đề
bàn
chia tay
chút
chế
cuộc đời
có tiền
công nhận
cảm ơn
giọng
hồi nhỏ
hợp
khỏi
luật
là có
lạ
nhiên
nội
phá
phần
quán
rơi
thì không
thông
thú
thất
trâu
tí
vời
ám ảnh
ít
đen
đi xem
đáng sợ
đéo có
đẹp trai
đối
ảo
<num> <num>
<num> người
bay
buồn cười
cay
chị em
chọn
cầm
cắt tóc
gian
giúp
giỏi
gì đâu
la
là không
lừa
mê
mơ
mẹ tao
nhật
năm nay
nữ
thử
trở
tích
tại sao
uống
xã
ô
đem
đi chơi
điện thoại
đàn ông
đùa
đặt
ỉa
con bé
cá
có cái
cũng phải
cậu
cặc
cục
dưới
dầu
dậy
khách
khốn
kìa
lao
lun
lông
mà tao
mình không
mẹ mày
mừng
nghỉ
ngày nào
ngắn
ngọt
nước mắt
quyền
sợ vãi
tao đang
tao đã
thiếu
thì tao
tiên
trách
tối
vọng
đuổi
đóng
đập
<num> con
<num> k
ai cũng
bản thân
bố mẹ
con chó
cuối cùng
gọi là
hiền
hẳn
ko
làm sao
lớp <num>
mà vẫn
móng
mới biết
nhìn mặt
nhờ
niên
nó cũng
phê
phục
rớt
sau này
thì có
tinh
tàu
xã hội
xóm
yêuc
áp
ông này
đau lòng
đêm
đứa nào
ở đâu
cáo
cấm
dm
giàu
hát
học sinh
khá
không làm
lai
ly
là một
lịch
lỡ
mặt luôn
mở
này là
nó đi
tao đéo
thanh niên
thái
thì cũng
thớt
vậy mà
ôm
đạo
ảo tưởng
<num> đứa
béo
bất hạnh
cho mình
cái lol
cạnh
của mình
giữ
gà
gì vậy
gấu
hoàn
hàng xóm
hình như
hôm nay
hại
khôn
không thấy
kiểu gì
là gì
lương
lại còn
niềm
nóng
nạn
rõ
sao không
sạch
sắp
thì lại
thật sự
thời gian
triệu
trung thu
tận
vào mặt
vỡ
xem phim
yêu quá
óc
được <num>
địt
ở nhà
ủa
<num> thằng
biệt
bọn này
chục
con cặc
con mèo
cấp <num>
của người
duyên
dẫn
dữ
giật
gym
hay không
hoá
hè
hóa
không bao
không cho
không cần
không muốn
kiếm
kì
lợn
mạng
như con
nhưng vẫn
này chắc
quá đi
quê
quỳ
răng
sao mà
sông
sẽ không
tao bị
tao là
tao lại
thèm
thả
tiêu
trọng là
tuyệt vời
tán
té
tư
tượng
tỉnh
tục
viện
và cái
vầy
xem đi
xuất
yêu nhau
đã từng
đúng rồi
đầy
đậu
ế
ổng
<num> ngày
<num> triệu
buổi
bố mày
chăm
chấp
chủ tịch
chữ
có thật
có được
cũng là
cơ mà
của tôi
cứt
dục
giản
gặp tao
ha
hiểu sao
ho
hoa
hoặc
hành động
hạ
hết rồi
khốn nạn
kiếp
kỷ
làm được
lẽ
lợi
mà làm
mày không
máy
nghiệt
nghề
ngã
nhá
nhìn thấy
nhưng mà
nhận ra
năm rồi
nắng
ra là
riêng
suy
sướng
thương quá
thấp
thế kia
trẻ trâu
trừ
tuần
tịch
tử
vui vẻ
vẫn còn
yêu thương
đi qua
đéo hiểu
đạp
đất nước
đẻ
đốt
đổi
độc
đụ
đứa con
đức
ơ
ấm
ah
boss
bóng
bếp dầu
cha mẹ
chiều
cho người
chưa có
chắn
chết mẹ
chứng
cái mặt
có những
có phải
cũng muốn
cũng vậy
cả <num>
cẩn
dành
gửi
hihi
hậu
khiếp
không nhỉ
kém
liền
làm việc
lí
lúc nào
lần đầu
may mắn
mà có
mà nó
mình cũng
mắn
mỏi
ngôn
nhiều người
nhạt
nhập
nhắn tin
nặng
phết
rút
sản
tan
tao có
tao tao
thua
thận
trăm
trượt
tây
tương
tức
vả
vẫn chưa
vẫn là
xin lỗi
xuân
xúc
đã làm
đéo nào
đòi
đông
đơn giản
được cái
đọc bình
ước gì
ấn
anh em
ba cái
bán hàng
bò
bước
bọn nó
bởi
cho anh
cháy
cái thứ
cô giáo
cô gái
cưới
cứng
cứu
danh
dăm
dỗ
giao
giáo dục
giống tao
giờ thì
gây
gì có
gặp được
gớm
hưởng
họp
không dám
không nói
không sợ
khúc
kiểu này
là cái
là được
làm cho
lái
lại là
mà bị
mà cứ
màn
màu
mày có
mấy ông
ngành
nhiệm
nhìn cái
nhớ lại
này mà
này đi
nó là
nấu cơm
nếu không
phải nói
rượt
rồi đấy
suốt ngày
sừng
sử
tao mà
thiết
thì sao
thảo
thấy nó
thật là
thằng này
thế mà
tuy
tầm
tết
tớ
u
video này
vẽ
về nhà
đâu có
đéo biết
được như
đấu
đầu tiên
địt mẹ
đội
ổn
ở đây
_
admin
biển
bất ngờ
bắt đầu
cho mấy
chuyện buồn
chắc chắn
chọc
co
các bác
cơ hội
cẩn thận
da
dăm ba
dạo
dừng
giảm
giờ mới
giữa
gì nữa
gắng
hoài
hoàng
hà
hú
hệ
hỏng
i
không bị
không quan
không thì
khỏe
khủng
kinh dị
kết hôn
kịp
liên quan
làm tao
lâu lắm
lò
lạc
lần sau
lắm rồi
man
miệng
mà cũng
mà sao
mát
mông
mẹ rồi
một con
một thời
nghiệm
ngoại
nhưng nó
này có
nát
nó còn
nó dí
nó sẽ
nữa thì
per tao
phẩm
ruột
rất nhiều
sinh nhật
so
sĩ
sắc
sữa
tao cười
tao sợ
tha
thì nó
thì phải
thể loại
tra
trà
trắng
tương lai
tặng
tệ
tổ
tởm
tự nhiên
vậy là
vệ
với mày
xem xong
yếu
ích
ăn cơm
đi tù
được thì
đắng
đừng có
biến
bớt
bụng
ca
chim
cho em
chàng
chơi với
chưa bao
chớ
cute
còn gì
có con
có ý
cô đơn
cũng đéo
cưng quá
cặp
cố gắng
cổ tích
của bạn
của em
dạ
ghi
gì cả
hiệu
huynh
hơn cả
hư
hồ
kaka
kem
khi bạn
khí
kkkk
kéo
kẻ
kệ
kỉ
luôn á
là biết
lớn lên
lừa đảo
lửa
miếng
mà còn
màn hình
mái
máu
móng tay
mùa
mối
mụ
mức
nghe lại
nghiêm
nghèo
người dân
người lớn
ngược
nhìu
nhưng không
nhục
những gì
niệm
nào thì
này rồi
này xem
nó làm
nó đéo
nọ
nữa chứ
per mày
phải có
quay phim
quảng
rác
rắn
rằng
rồi còn
s
suy nghĩ
sân
súc vật
sợ quá
tao còn
tao vẫn
tham
thanh xuân
thuật
thì mình
thầy
thật đáng
thế nhỉ
thế thì
truyền
tránh
trêu
tóc xong
tỏ ra
vãi_chưởng
vũ
vậy thì
xây
án
đáng yêuc
đã có
đó mà
đĩ
đảo
đẹp quá
đến giờ
đền
để làm
ư
<num> câu
<num> tháng
<num> tuổi
biết bao
biết là
bày
bó
bạn trai
bắn
bồ
chua
chép
chả có
chỉ sợ
chỉ để
chịu được
chứ có
con nhện
các anh
có khi
có lẽ
có một
có tâm
công an
cả ngày
cảm động
của anh
của con
du
dân trí
dã
dỗi
dở
giấy
giận lại
giết người
gọn
haizz
hay lắm
hay sao
hòa
kinh nghiệm
kiện
kế
liệu
là vậy
làm như
láo
lâu rồi
lưu
lại có
lại không
lấy vợ
lầm
lần rồi
mà là
mày là
mặt con
mọc
mỗi ngày
một cái
một câu
mới có
ngu như
nguyện
ngôn tình
nhà mình
nhà người
như <num>
như người
nhầm
này cũng
p
phạt <num>
phải con
phải là
phụ huynh
quá rồi
quốc
ra cái
ra đường
sao mày
si
sư
sợ nó
ta có
tao mới
tao với
thang
thiên
thuộc
thôi cũng
thấy thương
thấy tội
thần kinh
thật ra
tiền mua
tranh
trí thấp
trước khi
trốn
trộm
trời ơi
tàn
tác
tình cảm
tôi không
tôi đã
tập gym
tắt
tỏ tình
tốt nhất
tồn
tổn
tụt
tỷ
vi
váy
vấn
vẩn
vậy nên
vỉa
với nhau
với tao
vứt
xem cái
xem mà
xài
xàm
xác định
xô
âm
í
óc chó
đi cho
đi đâu
đái
đít
được gì
được không
được rồi
đỉnh
đống
động lực
đừng bao
ai ngờ
anh ấy
auto
b
ban
biết nó
buồn quá
bả
bắt nạt
bố tao
canh
cho chúng
chuyện này
chúc mừng
chưa thấy
chắc tao
chỉ mong
chỉ muốn
chỗ khác
chủ thớt
chức
con lợn
con ngỗng
con nhà
cu
cà
cái con
cân
cãi
còn có
còn tao
có mà
có ngày
có đứa
cũng hay
cơn
cười vãi
cảm xúc
cần gì
cắm
cục súc
của nó
d
dâu
dòng
dẹp
em không
ga
game
ghép
ghét nhất
giải quyết
giật mình
giờ tao
gậy
hay là
hú hồn
hút
hết hồn
họa
hồi bé
hồi xưa
hộp
không chịu
không hiểu
không thích
khắc
khổ thân
kiểm
linh
lol gì
là phải
là thằng
làm thế
lành
lười
lại cho
lại vẫn
lần tao
lỗ
lộn
lựa
m
mi
mình có
mình là
mùi
mũ
mất dậy
mặn
mặt nó
mổ
mới là
mới thấy
mới được
ngoái
người không
người như
ngưỡng
ngầu
nhàng
nhẹ nhàng
nhể
niềm tin
này phải
này tao
nó cười
nó mà
nó mới
nó ăn
nói chung
nói gì
năm ngoái
năm nào
năm sau
nước pháp
nạt
nồi
nỗi đau
per anh
per nhớ
phim hay
phân
phút
phường
quanh
quay lại
quyết định
quảng cáo
quỷ
rộng
rụng
sao lại
sau khi
sóc
sẻ
sẽ có
sửa
ta không
tag
tao chỉ
tao sẽ
thay đổi
thánh
thâm
thơ của
thằng con
thằng kia
thẳng
thủ
trang
trầm
tuổi trẻ
tát
tín
tô
túi
tấm
tồn tại
tổn thương
ve
và ý
vãi ra
võ
vỉa hè
với người
vờ
xong tao
yêu vãi
z
ái
đa
đi coi
đi mà
đi rồi
đi đường
đâu không
đéo thấy
đương
đấm
đằng
đến khi
đến lúc
ốc
anh chị
anh có
anh ơi
ba mẹ
bá
bác sĩ
bè
bại
bạn này
bắc
bể
bị chửi
bị nó
che
cho đi
chuyên
chuẩn bị
chuẩn mẹ
chuột
chân ngắn
chúng tôi
chưa biết
chạy xe
chảy
chấm
chời
chợ
con cháu
cá nhân
cái thằng
cái video
có cơ
có quyền
có vẻ
cô ấy
cười ỉa
cả thế
cảnh này
cần phải
cờ
của mày
của ông
cửa nhà
dành cho
dơ
dạng
dạo này
dắt
dịch
dựng
em nó
em đã
fan
giải trí
gì nó
gì thì
gì đó
gấp
h
hay nhất
hay và
hay vãi
heo
hi
hic
hix
hy
hài hước
hôm qua
hơn <num>
hơn là
hước
họp lớp
hứng
khai
khi tao
khoẻ
khó khăn
không nên
khăn
lao động
là do
là hay
là như
là sự
là đây
làm con
làng
lúc nó
lưng
lần đi
mà thôi
mà đéo
mày cũng
mãi mãi
mình mà
món
mõm
múi
mấy anh
mẫu
mẹ đi
mộ
một người
na
nghệ
nhiều khi
nhiều lúc
nhiều tiền
nhà nước
nhân tính
nhìn nó
như vầy
nhắc
nhổ
nhớ cái
những ngày
những thứ
no
nv
này sao
nó chỉ
nó có
nó ra
nói là
nước ngoài
nướng
nợ
nửa
phong
phú
phải không
phải làm
phố
phục vụ
ra được
rẻ
rồi mới
rồi đó
sao có
say
sát
sóng
sờ
tao biết
tao như
tao thích
tao toàn
thuê
thành công
thì mới
thì thôi
thì đéo
thì đừng
thích con
thính
thông minh
thú vị
thải
thất tình
thấy hay
thấy vui
thật tuyệt
thằng quay
thế thôi
thị
thờ
tiến
trong cuộc
truyện
trưởng
trượt phát
trở nên
tu
tóm
tỉ
tốt đẹp
tụi nó
từ đó
vkl
vl
vn
vào nhà
vâng
vấn đề
vẫn thấy
vớ
vớ vẩn
với mẹ
với nó
xíu
xạo
xả
áp dụng
đcm
đi ngang
đi tập
đi được
đàng
đám
đâm
đúng lúc
đĩa
được vậy
đấy là
đặc
để tao
đỏ
đời tao
ước mơ
ảnh hưởng
ấy chứ
ức
ứng
<num> mà
a
ai đó
bà này
bàn tay
bé xinh
bên cạnh
bông
bướng
bạn có
bảo hiểm
bảo vệ
bật
bắt được
bằng con
bị ngỗng
bỏ mẹ
bốc
chiếc
chiến
chiếu
cho ai
cho mày
cho tôi
cho vào
chuyển
chuyện mắt
chàng trai
chê
chó mà
chăm sóc
chạy ra
chấp nhận
chắc cũng
chắc là
chỉ vì
chống
chứ còn
coi mà
con mụ
con yêu
con điên
cua
các em
cái bếp
cái kiểu
cái quần
cái đoạn
cánh
còn hơn
có gấu
có thêm
công tình
cú
cũng như
cũng đi
cư
cười với
cả các
cả một
cả nhà
cả đời
cột
củ
của họ
của nhà
cức
dcm
dung
dâm
dây
dã man
dí chạy
dính
dưng
dọn phòng
em có
em cũng
em gái
em mà
em sẽ
em tao
em đi
facebook
fan cứng
gai
giáo viên
gió
giả vờ
giới này
gì để
góc
hahaha
hi vọng
hiểu được
hoại
huyền
huyền thoại
hy vọng
hành tinh
hào
hình ảnh
