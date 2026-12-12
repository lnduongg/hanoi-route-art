# B.12 — Map Boundary & Label System
**Trạng thái:** Thiết kế đã thống nhất; chưa triển khai engine.
**Phụ thuộc:** B.11 — District Map Engine. Không thay đổi GraphML, PBF, thuật toán tìm đường hoặc các lệnh hiện có trong commit tài liệu này.

## 1. Mục tiêu
- Bản đồ điều hướng tối màu lấy cảm hứng từ Google Maps, tự render từ dữ liệu OpenStreetMap, không sử dụng ảnh/tile/logo Google.
- Phân cấp đường lớn, đường nhỏ, ngõ; hiển thị tên đường thực tế, sông/hồ, ranh giới và tên khu vực.
- Route Art chỉ dùng hình học đường có thật, màu xanh sáng và nổi bật nhất; không tô vùng nhân vật, không khép kín contour hở ở mép frame.
- Chọn khu vực cho từng phân đoạn video theo chất lượng routing; camera, tỷ lệ và nhãn cố định trong một phân đoạn. Không chọn lại district cho mỗi frame một cách độc lập.
- Panel bên phải ghi khu vực hiện tại, các khu vực đã sử dụng, thời gian và tổng chiều dài các lượt đi qua cạnh ở frame hiện tại (không hàm ý một hành trình duy nhất cho nhiều contour rời).

## 2. Dữ liệu và địa giới
- Tái sử dụng data/maps/hanoi_full_walk.graphml, file Vietnam PBF ngày 11/12/2026 và boundary GeoJSON hiện có. Không tải lại mạng đường.
- B.11 cần một bộ Polygon/MultiPolygon được kiểm chứng gồm 12 quận cũ: Hoàn Kiếm, Ba Đình, Đống Đa, Hai Bà Trưng, Cầu Giấy, Thanh Xuân, Tây Hồ, Hoàng Mai, Long Biên, Hà Đông, Nam Từ Liêm, Bắc Từ Liêm. Đây là vùng địa lý lịch sử trước 01/07/2025, không phải cấp hành chính hiện hành.
- File dự kiến data/boundaries/hanoi_legacy_districts.geojson; properties: district_id (slug ASCII ổn định), name_vi, boundary_epoch, source, source_date, license. CRS EPSG:4326 khi lưu; chuyển EPSG:32648 để tính toán/render.
- Không giả lập polygon, không dùng phường hiện hành thay cho quận cũ. Địa giới lịch sử cần nguồn được phép sử dụng và kiểm chứng đủ 12 vùng; chưa xác nhận bộ dữ liệu cụ thể. PBF trích xuất đường hiện tại chỉ chứa highway và node tham chiếu, không đủ để tái tạo polygon hành chính hay mặt nước. PBF toàn quốc hiện hành cũng không được coi là snapshot lịch sử.
- Kiểm tra polygon hợp lệ, tên/ID duy nhất, phạm vi Hà Nội và chồng lấn bất thường; không tự gán tên sai khi thiếu dữ liệu. Lưu provenance và license riêng cho từng nguồn.
- Tên/phân loại đường: đọc name và highway từ GraphML nếu có, xử lý giá trị scalar/list do OSMnx simplify; kiểm tra dữ liệu thực tế, bỏ nhãn thiếu tên hoặc mơ hồ. Bổ sung dữ liệu đường nền/mặt nước riêng từ PBF gốc ở bước sau nếu cần; không mặc định graph đi bộ là toàn bộ mạng đường xe cơ giới. Mặt nước lấy polygon thật (natural=water, waterway=riverbank, ...) khi có nguồn đầy đủ; không vẽ giả hoặc che đường/cầu.
- Attribution OSM hiển thị dễ đọc ở góc bản đồ, bổ sung https://www.openstreetmap.org/copyright trong credits/mô tả video; ghi nguồn và giấy phép lớp dữ liệu khác, kiểm tra nghĩa vụ ODbL đối với dữ liệu dẫn xuất trước khi phát hành. Không sao chép Google Maps.

## 3. Layer order và style mặc định (đề xuất)
| Z-order | Layer | Color | Quy tắc |
|---|---|---|---|
| 0 | Land/background | #101820 | nền tối, không vẽ frame border |
| 1 | Water | #132D3D | chỉ polygon thật, nếu thiếu thì tắt |
| 2 | Minor roads | #2A3640 | ngõ nhỏ/footway mảnh, giảm chi tiết khi zoom xa |
| 3 | Local roads | #3D4B56 | residential/unclassified |
| 4 | Major roads | #566672 | primary/secondary/tertiary và đường lớn có trong dữ liệu |
| 5 | Administrative boundaries | #768592 | nét đứt mảnh, deduplicate đoạn ranh giới chung |
| 6 | Labels | #81929F | tên đường và khu vực tiếng Việt, chống chồng lấn |
| 7 | Route art | #60A5FA | ưu tiên tương phản; đường thật, không nội suy giả |
| 8 | Debug only | #F5A623 | contour mục tiêu/waypoint/điểm chất lượng |
| 9 | UI/attribution | #DCE6EE | bên ngoài vùng art; không che route |

Cinematic: lớp nền giảm tương phản, nhãn chọn lọc, không vẽ contour vàng, waypoint hay khung art. Debug: ranh giới rõ hơn, contour vàng, waypoint/sai lệch/chất lượng nếu có. Không ghi điểm giả khi scoring chưa triển khai. Mọi giá trị màu/độ rộng là mặc định để kiểm thử trực quan.

Nhãn: gom đường cùng tên theo các đoạn liên thông, chọn đoạn đủ dài ở mức zoom hiện tại; góc chữ theo tiếp tuyến, lật hướng để dễ đọc. Bố trí theo tọa độ pixel tại camera cố định; ưu tiên nhãn khu vực, đường chính, rồi đường nhỏ; bounding box/halo để tránh đè chữ. Giới hạn mật độ, không vẽ nhãn dưới độ dài tối thiểu, không dịch chuyển nhãn theo từng frame. Font Unicode có đủ glyph tiếng Việt, fallback được kiểm thử, không phân phối font không có quyền. Route art nằm trên nhãn; các vị trí bị đường art che có thể chấp nhận trong một số frame, không di chuyển nhãn gây nhấp nháy. Có thể tắt tên đường độc lập với tên khu vực.

## 4. Kiến trúc đề xuất
Giữ module config.py, map_engine.py, viewport.py, contour_engine.py, routing_engine.py, renderer.py, cli.py hiện tại.
- district_engine.py (B.11): xác thực boundary, xây cache district graph từ graph toàn Hà Nội, chọn viewport, không sửa graph gốc. Cảnh báo khi route vượt district; chỉ tính route trong vùng cho chế độ strict, không vẽ đường giả nối qua vùng thiếu đường.
- map_layers.py: chuẩn hóa road tags, phân nhóm hình học; clipping lớp nền theo viewport; dedup edge hai chiều bằng geometry và thuộc tính; water/boundary tùy chọn.
- label_engine.py: chọn vị trí/góc chữ, đo bbox, collision avoidance, cố định layout theo camera.
- renderer.py: render nền và overlay riêng, thêm tham số optional; tương thích lệnh cũ.
- style.py + configs/styles/cinematic.toml + configs/styles/debug.toml: cấu hình render tập trung.
- panel_renderer.py (giai đoạn D): metadata phân đoạn và history; không thay đổi tọa độ routing.
- tests/test_district_engine.py, tests/test_map_layers.py, tests/test_labels.py, tests/test_renderer.py: unit/regression tests, không phụ thuộc download.

## 5. Config đề xuất
```toml
[map]
background = "#101820"
show_roads = true
show_water = true
show_boundaries = true
boundary_level = "legacy_district"
show_district_names = true
show_road_names = true

[roads]
major_color = "#566672"
local_color = "#3D4B56"
minor_color = "#2A3640"
major_width_px = 1.8
local_width_px = 0.9
minor_width_px = 0.45

[labels]
font_size_px = 13
district_font_size_px = 18
min_road_length_px = 85
max_road_labels = 35
color = "#81929F"

[route]
color = "#60A5FA"
width_px = 3.5

[panel]
enabled = false
language = "vi"
show_area_history = true
show_route_length = true
show_quality_score = false
```
Panel mặc định tắt ở render ảnh test; bật khi ghép video. Debug override tương ứng; kích thước tính theo pixel đầu ra, không trộn point và pixel.

## 6. CLI dự kiến, chưa hoạt động
```powershell
uv run python main.py district prepare --all
uv run python main.py district preview --district dong_da --style cinematic
uv run python main.py district compare --input data/input/bad_apple_frame.png
```
Thêm tùy chọn --style cinematic/debug và --no-road-labels, --no-boundaries khi tích hợp; giữ các lệnh urban/full_hanoi trước đây.
Kết quả dự kiến: output/districts/<district>/map_cinematic.png, map_debug.png và ảnh so sánh 12 khu vực. Các file cache cục bộ không push GitHub.

## 7. Video và cache
- Video mục tiêu ban đầu 1920x1080 (16:9); bản đồ bên trái 1440x1080, panel 480x1080. Giữ art viewport 3:2 hiện hành bằng fit 1440x960 trong map viewport hoặc mở rộng phần nền 60px phía trên/dưới; không kéo giãn nhân vật. Bố cục/tỷ lệ có thể điều chỉnh sau preview.
- Nền (roads/water/boundaries/labels/attribution) render một lần cho mỗi camera/scene; cache key gồm fingerprint graph, dữ liệu boundary/water, viewport, kích thước pixel, style, font và version. Frame chỉ render tuyến xanh và metadata động rồi composite.
- Panel ghi tên vùng đang dùng và đánh dấu dòng active; lịch sử giữ ổn định khi chuyển khu vực. Không hiển thị tên khu vực như đơn vị hành chính hiện hành. Chất lượng chỉ hiện sau khi B.13 chấm điểm thực tế.
- Chuyển vùng tại scene cut hoặc khi chất lượng xuống dưới ngưỡng nhiều frame liên tiếp; ưu tiên không chuyển vùng liên tục. Chấm điểm nhiều frame đại diện, sau đó quy hoạch động với switching penalty; không phá nhịp nguồn. Chi tiết scoring/transition là sprint sau.

## 8. Thứ tự và tiêu chí nghiệm thu
B.11: tìm/kiểm chứng bộ boundary lịch sử, tạo cache graph từng vùng, chạy cùng frame trên 12 khu vực, tạo contact sheet.
B.12a: road hierarchy, boundary, labels và font; render map preview trước khi routing; cinematic/debug.
B.12b: optional water và cache background; không chặn routing khi thiếu water.
B.13: quality scoring chuẩn hóa theo pixel, coverage/precision/detour.
B.14: shortlist/smart waypoint, detour limiting, chọn vùng và giữ camera theo phân đoạn.
C/D: batch video, background cache reuse, temporal stability, panel, transitions, export.

Acceptance:
- 12 vùng có tên và polygon hợp lệ kèm nguồn/mốc lịch sử, không dùng ranh giới đoán.
- Đường/nút dữ liệu thực tế; tên đường lấy từ tag nguồn, dấu tiếng Việt rõ, kiểm thử list/None/missing name.
- Viền hành chính không trùng, không tạo khung bao quanh frame; label không chồng label trong viewport thử.
- Route xanh nằm trên nền, vẫn nhận diện được ở output 1920x1080; route edge IDs và chiều dài không thay đổi khi toggle lớp render/style.
- Cinematic không có overlay debug; debug dùng dữ liệu thực; test synthetic plus preview thật tối thiểu Hoàn Kiếm, Đống Đa, Cầu Giấy.
- Cache nền tái sử dụng giữa frame cùng camera; không tải lại PBF; test legacy urban/full_hanoi không regression.
- So sánh ít nhất 3 frame đại diện trước khi chấp nhận vùng vẽ; kiểm tra vị trí nhãn cố định, nguồn dữ liệu hiển thị đầy đủ.

## References
- Hà Nội vận hành chính quyền hai cấp từ 01/07/2025: https://hanoi.gov.vn/videos/ha-noi-cong-bo-nghi-quyet-sap-xep-don-vi-hanh-chinh-van-hanh-chinh-quyen-hai-cap-tu-1-7-2025-425063022371804.htm
- Nghị quyết 1656/NQ-UBTVQH15: https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-quyet-so-1656-nq-ubtvqh15-sap-xep-cac-dvhc-cap-xa-cua-thanh-pho-ha-noi-nam-2025-119250616192433872.htm
- OSMnx tag settings/graph_from_pbf: https://osmnx.readthedocs.io/en/latest/user-reference.html
- OSM attribution: https://osmfoundation.org/wiki/Licence/Attribution_Guidelines
