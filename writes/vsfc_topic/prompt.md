You are writing the initial weights of a small neural-network text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

Vietnamese student feedback about university courses. Class 'lecturer': the instructor or their teaching; 'training_program': course content, curriculum or course organisation; 'facility': classrooms, equipment or other physical resources; 'others': feedback outside these three topics.

Classes, in output order: `lecturer`, `training_program`, `facility`, `others`

## The network

- Input: a binary bag-of-words vector over the 2000 vocabulary terms listed below. A term is 1 if it occurs in the text, else 0. Terms are lowercased unigrams and bigrams (two tokens joined by one space). Placeholders: `<url>` any link, `<phone>` a phone number, `<email>` an email address, `<num>` any number, and masked fields such as `<money>`, `<name>`, `<date>`, `<time>`.
- Hidden layer: exactly 16 units, `h_j = ReLU(bias_j + sum over terms of weight_j[term] * x[term])`.
- Output layer: one logit per class, `logit_c = bias_c + sum_j weight_c[j] * h_j`, followed by softmax.

Every weight you do not write starts near zero, and the network will afterwards be trained on labelled examples starting from your weights. Make each hidden unit a detector for one recognisable cue, give it a short descriptive name, and connect it to the classes it is evidence for.

## Rules

- Exactly 16 hidden units. Each has a `name`, a `bias` in [-1, 1], and `weights`: at most 60 vocabulary terms, each with a weight in [-3, 3]. Use only terms copied exactly from the vocabulary; terms not in it are discarded.
- Output: `bias` with one number per class and `weights` with, per class, a list of 16 numbers (one per hidden unit, in order), all in [-3, 3].
- Reply with one JSON object and nothing else, in this shape:

```json
{
  "hidden_units": [
    {"name": "...", "bias": 0.0, "weights": {"term": 1.5, "other term": -0.5}}
  ],
  "output": {
    "bias": {"lecturer": 0.0, "training_program": 0.0, "facility": 0.0, "others": 0.0},
    "weights": {"lecturer": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "training_program": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "facility": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "others": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
  }
}
```

## Vocabulary (2000 terms, most frequent first)

viên
giảng
dạy
sinh
thầy
học
sinh viên
tình
bài
nhiệt
và
nhiệt tình
không
có
rất
hiểu
cho
giảng viên
nhiều
dễ
tập
thực
cô
tâm
với
nên
dễ hiểu
thức
môn
tận
bài tập
kiến
giảng dạy
được
hơn
hay
của
kiến thức
lớp
em
cần
trong
để
hành
các
thực hành
tốt
làm
quá
khó
vui
thầy dạy
môn học
cho sinh
giáo
là
truyền
về
chưa
<num>
tận tâm
cách
đạt
lý
trình
giờ
khi
tính
truyền đạt
một
những
thể
đề
giáo viên
thời
dẫn
giải
lên
đến
nói
chỉ
dạy rất
thuyết
việc
dụng
nhưng
với sinh
hơi
như
giúp
hướng
kỹ
còn
gian
tận tình
thêm
thời gian
tiếp
rất nhiệt
tiết
trên
dung
quan
đủ
ra
thì
lý thuyết
nội
năng
nội dung
lại
này
phần
hướng dẫn
bị
cũng
vào
mà
động
quả
tạo
phòng
giảng bài
đi
sự
rõ
tài
hợp
học sinh
liệu
thu
khá
vẻ
cấp
vui tính
điểm
đúng
tế
hiệu
nhanh
thực tế
tài liệu
hiệu quả
lên lớp
vui vẻ
máy
phải
thi
cô dạy
có thể
dạy nhiệt
đầy
khó hiểu
slide
pháp
đầy đủ
buổi
thầy rất
mới
bài giảng
dạy dễ
cao
kỳ
ví
dụ
thường
ví dụ
ít
thiết
vì
gì
lượng
án
số
thầy giảng
theo
phương
không có
của sinh
nghe
thiện
viên dạy
tiếp thu
viên nhiệt
đáp
phương pháp
bảo
công
học tập
cung
luôn
cung cấp
cảm
wzjwz
wzjwz <num>
đồ
dạy hay
nhà
tình và
đồ án
nhiều bài
để sinh
ý
trường
thông
thấy
huyết
viên có
vấn
đã
biết
anh
mong
quan tâm
vấn đề
đó
chất
trước
báo
rất hay
tự
chi
nhiều hơn
sử
liên
mắc
của thầy
sau
sử dụng
hứng
khả
thân
nghỉ
khả năng
thắc
cụ
hỏi
thắc mắc
từ
đưa
chi tiết
gần
đúng giờ
làm bài
đảm
hài
khác
tiếng
thú
viên không
ở
trên lớp
nào
cả
sẽ
đảm bảo
có nhiều
tâm nhiệt
thích
viên giảng
tình giảng
sát
thân thiện
giải đáp
điều
cụ thể
nhất
gây
xuyên
lúc
rất tận
thường xuyên
cập
giúp sinh
hình
hệ
đỡ
cô rất
nâng
nắm
qua
thực tiễn
tiễn
trọng
rất dễ
cơ
cuối
bạn
chất lượng
chương
thiết bị
đổi
tăng
chuyên
người
sâu
áp
hơi khó
rồi
giúp đỡ
bài học
cho bài
chán
câu
môn này
nhóm
ràng
ngoài
lòng
viên rất
hoạt
quá nhiều
rõ ràng
tâm huyết
đầu
tiếng anh
bằng
nhật
thay
tới
viên tận
bắt
độ
chương trình
cập nhật
hết
nữa
phù
hứng thú
phù hợp
kết
do
kỹ năng
thầy wzjwz
đồng
bổ
cực
nghĩ
thầy nên
bản
cách dạy
dạy tốt
hoạt động
đối
năng truyền
quá trình
tương
cần có
hài lòng
tìm
một số
chúng
giờ học
mỗi
trung
tác
đôi
ạ
chiếu
hay và
mình
rất nhiều
đưa ra
các bài
cũng như
hợp lý
ngủ
yêu
cô giảng
thầy có
trang
em không
hiện
ứng
cách giảng
hiểu và
lời
nếu
thoải
thông báo
thật
tình với
vậy
buồn
mái
nhiều kiến
rất tốt
sửa
thoải mái
thương
tích
buổi học
trợ
viên nên
đạt kiến
chủ
giữa
gũi
nghiệm
thống
trễ
cầu
dạy tận
gần gũi
trong việc
từng
ích
ôn
đều
chúng em
dễ tiếp
phân
phòng học
về nhà
dạy của
không hiểu
cho nhiều
và nhiệt
buồn ngủ
chuẩn
có tâm
tình vui
và dễ
vẫn
ý kiến
cái
giáo trình
nâng cao
tin
tình tận
chậm
hơi nhanh
lực
nhỏ
thiếu
tình dễ
hỗ
nên có
hỗ trợ
kịp
máy chiếu
chấm
doubledot
kinh
rất vui
tra
tập trung
áp dụng
đạt tốt
đọc
hiểu bài
hoặc
kiểm
cuối kỳ
của giảng
hút
rộng
của môn
thầy nhiệt
dù
lắm
tốt hơn
hình thức
nên cho
thầy không
tập về
hợp với
thầy cho
viên cần
yêu cầu
chuyện
giảng dễ
kiểm tra
tham
trả
trả lời
tình trong
đa
toàn
đối với
kinh nghiệm
mở
phát
thế
tâm đến
chú
em nghĩ
giờ lên
thành
viên chưa
định
cùng
mắc của
mọi
nhiệt huyết
pháp giảng
thêm nhiều
thông tin
tại
và có
xem
chia
chính
các bạn
tâm với
và rất
đỡ sinh
cải
lần
mang
sinh động
tiết học
viên làm
đến sinh
câu hỏi
hòa
tuy
đánh
dạy không
dễ thương
hoàn
ngữ
code
giảng rất
không biết
không được
phòng thực
tuần
tình giúp
đáp thắc
bày
giao
liên hệ
liên quan
làm việc
nhà trường
cách truyền
giọng
thầy vui
tương tác
viên dễ
cần thiết
hay dễ
khó khăn
khăn
luyện
muốn
trình bày
tâm và
đôi khi
dạy hơi
hòa đồng
hệ thống
phong
trong quá
với học
đề thi
bài dễ
dài
dạng
khiến
mong thầy
một cách
tích cực
viên trong
ơn
bù
của cô
giải thích
lịch
mà không
thu hút
và tận
cho các
có những
em rất
giá
nhàm
nhàm chán
viên hiểu
vừa
cố
em thấy
giải bài
khảo
lập
moodle
mất
nhiều ví
đi học
đến lớp
bộ
cho học
không thể
mạng
nhận
và không
văn
ứng dụng
chung
lớp học
máy tính
nhau
nhìn
tìm hiểu
được học
cáo
dung môn
gặp
hơn nữa
sắp
viết
đánh giá
bài thực
báo cáo
bỏ
dạy kỹ
phòng máy
rất khó
trong giờ
trọng tâm
tụi
bảo giờ
cơ bản
dạy và
hiền
học kỳ
ngành
nhiên
trong giảng
tụi em
yếu
ôn tập
đang
chuẩn bị
chưa có
cảm thấy
lớp đúng
như vậy
nắm bắt
pháp dạy
thay đổi
thứ
viên thực
xác
chứ
học này
những kiến
tập và
xếp
cải thiện
danh
dùng
học không
minh
nghiêm
ngồi
nó
sai
sao
thầy tận
trong khi
viên truyền
viên vui
vài
bên
chỗ
có thêm
lớn
mục
nghị
so
trong lớp
trình học
trước khi
đặc
có một
có sự
cường
giảng hay
hài hước
hước
khi học
slide bài
thuyết trình
thực sự
tuyệt
tăng cường
tập nhiều
anh văn
chịu
gũi với
hiểu được
học được
khoa
kiện
lập trình
sửa bài
tham khảo
tư
tất
việc giảng
và giảng
đáo
đặt
biệt
chu
chút
chấm điểm
cô nhiệt
dạy khá
dạy quá
học và
không nên
làm đồ
ngày
nâng cấp
nóng
năm
sát với
sớm
vận
với thực
bám
bảng
chu đáo
cô wzjwz
cảm hứng
cảm ơn
dạy có
lab
sở
trang thiết
tránh
và thực
vọng
điểm danh
bổ ích
chủ động
công việc
giảm
hiểu nhiệt
hiểu rõ
hạn
học của
khó nghe
kém
nhưng không
quá nhanh
thầy nói
thật sự
tất cả
đề nghị
đủ kiến
khí
so với
sắp xếp
về môn
để làm
chuyên môn
cuốn
càng
cũ
cơ sở
cương
lỗi
mặc
trao
điều kiện
không khí
lấy
ngắn
sáng
trực
viên tự
vận dụng
âm
đề cương
bài rất
chưa được
có ý
dẫn đến
khi sinh
nghiệp
nổi
nộp
sau này
thú cho
thầy hay
toán
trao đổi
tuy nhiên
tập cho
tập thực
tục
viên và
với môn
xong
<num> <num>
bám sát
dẫn sinh
giác
gây khó
học môn
học thực
không cần
không rõ
ngay
trang bị
viên học
vị
xin
đây
<num> dạy
cận
họa
học rất
hội
không hài
mang tính
mặt
nặng
quan trọng
tạo được
tập để
viên hướng
bao
cho làm
chép
chỉ có
chỉ dạy
dạy học
không phải
không thông
mềm
mờ
thuyết và
thức thực
tiến
tiếp cận
tự học
việc học
vô
đáp ứng
ai
cũng không
học thầy
lan
luận
là một
phục
rất hài
sung
sức
tập trên
đặc biệt
báo trước
bổ sung
chức
em có
giao tiếp
khó tiếp
kết quả
kể
lòng về
minh họa
mặc dù
mức
nhớ
thức cho
viên nhiều
viên phải
viên thường
về bài
cho nghỉ
công bằng
công nghệ
của mình
cứu
deadline
gian học
giỏi
giữa kỳ
khá nhiều
nghệ
nhiều thời
riêng
rất thích
thú vị
trình giảng
trò
tình có
tình dạy
chú trọng
chưa tốt
các môn
cảm giác
hiểu tận
hầu
hệ thực
học cần
học lý
học quá
nhắc
những bài
những gì
nên giảng
phần mềm
phần thực
rất kỹ
sôi
thầy luôn
tổ
việt
vật
vời
đạt dễ
cấp tài
cần được
cứ
dạy vui
hay nhiệt
hành không
học để
khắc
kỹ càng
lan man
lâu
man
mẫu
nghiên
nghiên cứu
quyết
thay vì
thức tốt
trung vào
tuyệt vời
tâm lý
tổ chức
đó là
để học
dàng
dạy đúng
dễ dàng
em cảm
hiểu vui
không đảm
phút
quạt
rất có
sơ
sẻ
số lượng
theo em
tiếng việt
tác với
tình giải
vật chất
xét
áp lực
ảnh
<num> rất
bận
chia sẻ
cô nên
cần phải
gian lên
hy
hy vọng
hành cần
học bù
khiến sinh
kết hợp
nói chuyện
quá khó
rèn
thầy cô
truyền cảm
tôi
túc
tập hay
viên cho
đi trễ
đào
đã học
đôi lúc
<num> phút
<num> tiết
bọn
bọn em
cho việc
chắc
chế
các buổi
dung bài
giảng hơi
giới
gọn
hiểu hơn
hành và
hơn để
làm cho
micro
mấy
nắm được
quy
ra những
seminar
sở vật
thuật
trình độ
tình chỉ
tượng
viên lên
đa dạng
được kiến
đạt của
bất
chỉ bảo
chứ không
có bài
có khả
cô dễ
cấp nhiều
dạy còn
giảng kỹ
hai
làm sinh
lượng kiến
lớp và
như thế
nên dạy
phong cách
phòng lab
quan đến
thiện với
thu bài
thời lượng
thực hiện
chính xác
có kiến
cấp đầy
cần cho
cực kỳ
dẫn tận
em học
gia
hơn và
học nên
khoảng
khóa
không dạy
là môn
làm nhiều
mỗi buổi
nghiêm túc
sau khi
thêm các
tiêu
trong học
tâm sinh
tận tụy
tập hơn
tụy
và bài
vào thực
được nhiều
ở nhà
cho lớp
chuyên ngành
của em
giảng của
hoàn toàn
huyết với
hành nên
hơn về
không cho
kỹ hơn
muộn
nhiều tài
rèn luyện
sẵn
sống
thì không
trên moodle
tâm tới
tình hướng
tình tâm
tạo điều
viên nói
và vui
đào tạo
đại
bài và
cho môn
các ví
có <num>
cô cho
dạy chưa
dạy lý
dễ tính
giải quyết
gửi
hiểu dễ
hiện tại
hơi nhiều
học có
hồ
không chỉ
khăn cho
lịch học
mở rộng
nghề
nhiệm
như không
quả hơn
sáng tạo
thôi
thảo
trong các
trách
tính nhiệt
tải
tốn
tới sinh
viên nắm
và dạy
vào bài
đi dạy
đây là
để có
biểu
buổi thực
bớt
chưa hiểu
colonsmile
có gì
cần tăng
diễn
dung giảng
dạy cho
dụ thực
em xin
giới thiệu
hấp
hấp dẫn
hữu
khô
không thấy
loa
lớp không
mơ
ngôn
nhiều khi
nhiều kinh
nhiều lúc
ra nhiều
rất chi
rất tâm
sôi nổi
thiệu
thúc
thầy chưa
trong phòng
tình truyền
tạo cảm
tốt và
viên khi
viên luôn
và cách
và khó
đơn
bố
chú ý
còn hơi
có hiệu
cơ hội
dành
dạy nhiều
dụ minh
dụng thực
em mong
hư
học cho
học còn
hữu ích
khi giảng
liên tục
mong nhà
một môn
nhiều quá
nếu có
sâu vào
sự nhiệt
thầy chỉ
thầy thường
thể hiểu
thống nhất
thức rất
tinh
triển
trùng
tình luôn
tập của
viên khó
và cho
vẻ nhiệt
vững
đi sâu
điện
bài thi
bên ngoài
cho chúng
chủ yếu
chữ
các phần
các vấn
có cách
có phần
có tính
dạy thực
ghi
giản
giảng giải
giọng nói
hưởng
hạn chế
học hơn
học nhiều
không tạo
không đúng
lắng
lớp để
mail
nay
ngôn ngữ
ngữ pháp
nhiều hoạt
phát âm
quản
sách
theo kịp
thi cuối
thái
thì thầy
thầy cũng
thầy truyền
trình thực
trạng
trợ sinh
tính dạy
tính thực
viên về
và các
và làm
về các
ít bài
đạt chưa
động lực
đủ và
đứng
<num> buổi
bài hay
bằng tiếng
chơi
chỉ dẫn
chỉnh
chữa
các câu
các sinh
cách làm
cô giáo
cần nâng
cố gắng
của các
dung thực
dẫn thực
dễ gần
em hiểu
giảng lại
giấc
gắng
hay cho
hầu như
học trên
khá hay
không hướng
không phù
không tốt
kéo
mà thầy
nhất là
nhập
những phần
nên tăng
quá ít
sót
thi giữa
thức của
thức mới
tâm giảng
tình quan
tính và
tạo hứng
tốt dễ
tổng
tự tìm
viên thân
với lý
với những
website
xúc
đơn giản
đạt được
đầu tư
ơn thầy
ảnh hưởng
<num> h
bài kỹ
các thiết
còn chưa
có các
cô tận
cô vui
cấu
cộng
dõi
dụng giờ
giống
giờ dạy
giờ giấc
h
hay không
hành quá
hơn là
học là
không hiệu
không liên
kỹ và
lôi
môn khác
mơ hồ
mọi thắc
ngắn gọn
nhiều và
những câu
rất quan
theo dõi
thức cần
trong một
trở
tình cho
tăng thời
viên giải
và giải
và quan
về cách
với các
vụ
xa
điểm quá
đường
được sự
đề tài
định hướng
bàn
chuyên sâu
cuộc
có phương
của giáo
củng
cứng
duy
dạy khó
dễ chịu
dụng thời
giờ thực
góp
hiểu cho
học mà
học trong
hỏng
khá khó
không hợp
không đáp
kiểu
kẽ
kế
lôi cuốn
lẫn
lắng nghe
mô
mục tiêu
nghĩa
nghỉ học
ngoài ra
nhiều sinh
nhân
nhưng thầy
những ví
nên em
nên được
nộp bài
pháp học
phú
rõ hơn
sài
sàng
sẵn sàng
tham gia
thầy cần
thẳng
trong bài
trách nhiệm
trường nên
tình thân
viên biết
viên chỉ
viên còn
và hướng
vắng
với nhau
với nội
website môn
đăng
đẹp
đọc slide
buộc
bắt đầu
bộ môn
cho thêm
cho điểm
chưa thực
chạy
chẳng
chọn
các hoạt
các kiến
còn khó
cần giảng
cần thêm
demo
dưới
dạy nhanh
dẫn cụ
dụ cụ
dụng vào
dữ
game
hành của
hành nhiều
học khá
không gây
kiến của
kiện cho
liệu tham
là không
làm được
lượng môn
mức độ
nhiều chỗ
nêu
nói chung
phong phú
quát
ra đề
sơ sài
số buổi
thiết thực
thiện nhiệt
thái độ
thêm bài
thảo luận
thầy giáo
thầy hơi
thầy khá
thức <num>
thức và
trong công
trực tiếp
tính giảng
tưởng
viên khá
viên lý
viên đã
biệt là
cuối cùng
có hứng
cô nói
công tác
cấp cho
củng cố
dụng được
em cũng
giúp em
giờ và
hiểu tâm
hoàn thành
huyết và
hơn cho
học chưa
khan
khác nhau
khô khan
không báo
không sử
kết thúc
linh
liệu cho
liệu học
lạc
mất thời
một chút
nhưng lại
nói tiếng
nền
phát triển
phần lý
rằng
song
sâu hơn
thanh
thần
thể hơn
thức chuyên
tinh thần
tiết thực
trường hợp
trực quan
tình trạng
tốt cho
viên tiếp
viên để
vui và
và học
và luôn
và truyền
với lớp
web
đa số
đáp án
đồng với
động hơn
<num> tuần
bài hơi
bước
cao hơn
cho những
các thắc
có hướng
cô không
cạnh
cấp thêm
cần cải
của trường
dot
dạy chậm
dạy hiệu
dạy kiến
dạy đầy
dụng nhiều
giúp cho
giúp học
giờ giảng
gây buồn
gì cả
hiểu không
hôm
học thì
học vui
hỏi của
hứng cho
kiếm
lý do
lấy điểm
lớp đầy
mong cô
một vài
mục đích
nhiều vấn
những vấn
này không
phân bổ
phục vụ
quý
thêm những
thú học
thầy còn
thức môn
thức thầy
trong slide
tâm trong
tình chu
tạo sự
tốt nhiệt
việc dạy
việc nhóm
vô cùng
với em
với thầy
án môn
đâu
đích
được tốt
động trong
cuốn hút
cá
cá nhân
có liên
có thời
căn
cả lớp
cải tiến
cần nhiều
dung học
dòng
dạng bài
fraction
gian dạy
gian để
hay nhưng
hay rất
hi
hiểu có
hề
khi không
khi lên
không kịp
không nhiệt
kỹ lưỡng
làm gì
lưỡng
lại kiến
nghe giảng
nguyên
nhiều lần
nhiều phần
nhu
nhu cầu
những bạn
nên cập
nên học
nên không
nên đưa
nắm rõ
nổ
phải có
phải học
quản lý
rớt
sang
sau mỗi
thầy đã
thế nào
thể cho
thụ
thức giảng
thức sâu
trong môn
trò chơi
tâm giúp
tại lớp
tạo không
tập không
tập rất
video
và hiệu
và tạo
vẫn chưa
vẻ hòa
xem xét
xuyên cho
xuống
ích cho
đừng
ứng được
<num> và
bao giờ
biết được
bình
bảo thời
bụi
cho ví
chỉ là
courses
các kỹ
còn nhiều
có tài
cô có
cũng rất
cặn
cặn kẽ
doanh
dễ gây
dịch
giấy
hiện nay
hành trên
hơn trong
hơn vì
học tốt
học vào
học với
khi thi
khoa học
khoảng <num>
khá nhiệt
không giải
không theo
không tập
khăn trong
lưu
lại không
nghiêm khắc
nghỉ không
nghỉ nhiều
ngoại
nhận được
nhờ
những điều
nào đó
nên bỏ
nên sử
năng lực
năng nổ
phải làm
ra bài
ra các
số bài
sự tận
thu được
thêm tài
thầy đi
thức truyền
trong lúc
trúc
trẻ
tâm dễ
tình phương
tình rất
tốc
tốn thời
up
visual
viên cũng
viên cảm
viên giúp
viên hay
viên sử
và giúp
xem lại
âm thanh
đem
đông
được bài
được gì
được nội
đạt không
ổn
<num> là
biết cách
bài kiểm
báo nghỉ
bắt được
cao chất
chuyển
chép bài
chúc
chưa hiệu
chủ đề
cài
các phòng
cái gì
cám
cám ơn
căn bản
diễn đạt
dạy chi
dữ liệu
gian thực
giảm bớt
giữa các
gây hứng
góp ý
hay tận
hơi nhỏ
học ở
khá là
khích
khó tính
không hề
không học
không đủ
lai
loại
là <num>
lý hơn
lượng phòng
lớp muộn
lớp trễ
mà còn
môn thực
mạch
một buổi
nghĩ là
nhanh quá
nhiều bạn
nhưng vẫn
nào cũng
nên thay
nên tập
nói hơi
nản
nền tảng
phí
phòng đào
phản
quen
quy định
ràng hơn
rất nhanh
rất ít
rất đúng
sau đó
sâu rộng
thi thực
thu kiến
thì em
thích cách
thầy dễ
thức không
thức về
trình của
tình tạo
tương lai
tương đối
tảng
tập hơi
tệ
tốc độ
tốt nhất
từ đầu
tự làm
viên tham
viên tốt
viên đi
và đưa
vẻ tận
về kiến
về vấn
điều này
được thực
đạt rất
đến học
động nhóm
ồn
các lớp
cách thức
còn thiếu
có vẻ
cương môn
cả các
cần cung
cởi
cởi mở
doanh nghiệp
dạy môn
dạy sinh
dựng
gian và
giảng không
giảng lý
giảng đường
giống như
gì không
hay có
hay đi
hành cho
hành để
hưởng đến
học cũng
học khác
khi thầy
khá dễ
khó nắm
không quan
kiến gì
kể chuyện
liệu đầy
luyện tập
là thầy
lên bảng
lẽ
lớp hiệu
mong muốn
mà chỉ
mắc cho
nghỉ dạy
người học
nhanh và
nhiều cho
nhiều đến
nhẹ
những buổi
những môn
nên hướng
nói nhỏ
nói rõ
năng nghe
năng động
phân tích
quên
rất hiệu
rối
slide tiếng
soạn
số phần
số sinh
thiết kế
thì nên
thưa
thầy cung
thầy sẽ
thầy vẫn
thầy ít
thể dễ
thức chưa
thức đã
tiếp tục
to
truyền tải
tâm học
tình bài
tính dễ
tư duy
tạo nhiều
tập tốt
tập đầy
tối
từng sinh
viên cung
viên được
viên đến
và nói
và thân
vào lớp
với bài
với công
với giảng
xuất
xây
xử
đáng
đáp mọi
đúng trọng
đến việc
để thực
đời
đứng lớp
<num> người
bài của
bài không
bài toán
bài tốt
bị bài
c
cho một
chóng
chưa học
chưa hợp
chấm bài
chờ
các dạng
các nhóm
cáo đồ
còn ít
cũng có
cười
của bài
cứng nhắc
dung của
dạy những
dạy trên
dễ nắm
gì thêm
hiểu thầy
hình dung
hơn <num>
hơn một
học thêm
khe
khi làm
khi đến
khách
khó có
không nắm
không thực
không đi
kèm
kéo dài
