# ข้อมูลดิบของผลการทดลองทั้งหมด (รันใหม่ 3 พ.ย. 2026)

ได้จาก `bash sim/src/ramp_sim/run_all_data.sh` รอบเดียวทั้งชุด ใช้เวลาราวสองชั่วโมง
ค่าพารามิเตอร์ทุกตัวเหมือน RESULTS.md ไม่มีการเปลี่ยนแปลง

- planner: Nav2 NavFn จริง
- ขับ: Gazebo Harmonic แบบ headless
- รันใน DDS domain 74 ของ sim เอง

รูปทั้งหมดใน `../figs/` วาดจากโฟลเดอร์นี้ด้วย `python3 sim/tools/all_figs.py`
รูปไม่ได้วางแผนใหม่แบบ offline

## ตาราง (CSV, UTF-8)

| ไฟล์ | หนึ่งแถวคือ | คอลัมน์ |
|---|---|---|
| `scenes.csv` | หนึ่งฉาก | `scene` `group` `desc` `floor_h_m` (ความสูงชานพักหรือพื้นอาคาร) `start_x/y` `goal_x/y` `source` (ข้อกฎกระทรวงที่เป็นที่มา) |
| `planner.csv` | หนึ่งแผนของ Nav2 | `scene` `cond` (G / B50 / B30) `result` (ok / no-path) `route` `len_m` `n_poses` `costmap_check` |
| `drives.csv` | หนึ่งรอบที่ขับใน Gazebo | `scene` `cond` `route` (ทางที่ล้อผ่านจริง) `max_pitch_deg` `time_s` `result` (reached / status=6 คือไม่มีเส้นทาง) `end_x/y` `retried` (จำนวนครั้งที่รันซ้ำ ดูข้างล่าง) |
| `cost_scale.csv` | กวาด `cost_scale` ของ G ในฉาก S1 | `cost_scale` `route` `len_m` |
| `inflation.csv` | กวาด inflation ของ global costmap เงื่อนไข G | `scene` `inflation_radius` `cost_scaling_factor` `route` `len_m` |

ค่าในคอลัมน์ `route`:

| ค่า | ความหมาย |
|---|---|
| `A_gentle` | เลน A ทางลาด 1:12 (หรือ 1:10 ในฉาก R-ang10) |
| `B_steep` | เลน B 12° |
| `C_lethal` | เลน C 20° (ไม่มีเงื่อนไขไหนใช้) |
| `door1` / `door2` | ประตู 1 อยู่บนเส้นตรง ประตู 2 อยู่ด้านข้าง |
| `F_steep` | ทางเข้า F ตรงหน้า 12° (เป็น 1:10 ในฉาก E-110) |
| `R_ramp` | ทางเข้า R ด้านข้าง 1:12 |
| `between-lanes` | ไม่ผ่านทางลาด (S4 อ้อมขอบทางบนทางราบ) |

`costmap_check = ok` คือ costmap ที่ Nav2 ใช้วางแผนเป็นของฉากและเงื่อนไขนั้นจริง

- ขนาดและจุดกำเนิดตรงกัน
- ไม่ถูกกว่าต้นทุน static ของฉาก
- ตรงกับต้นทุน static ทุกช่องที่ inflation ไปไม่ถึง

ตรวจข้อนี้เพราะเคยมี planner จากรอบก่อนค้างอยู่และตอบด้วย costmap ของฉากอื่น

## ไฟล์ต่อรอบ

| โฟลเดอร์ | ไฟล์ | เนื้อหา |
|---|---|---|
| `plans/` | `<ฉาก>_<เงื่อนไข>.path.csv` | แผนของ Nav2: `x,y` (m, เฟรม map) |
| | `<ฉาก>_<เงื่อนไข>.costmap.npz` | global costmap ที่ NavFn เห็น |
| `drives/` | `<ฉาก>_<เงื่อนไข>.track.csv` | pose ground truth 20 Hz: `t_s` (วินาทีนับจากส่งเป้า) `x,y,z` `pitch_deg` |
| | `<ฉาก>_<เงื่อนไข>.plan.csv` | แผนแรกที่ navigator ได้รับตอนขับ |
| `cost_scale/` | `S1_cs<ค่า>.*` | แบบเดียวกับ `plans/` |
| `inflation/` | `<ฉาก>_r<รัศมี>_s<scale>.*` | แบบเดียวกับ `plans/` |
| `repeat/run1/`, `repeat/run2/` | `R-w90_B30.*` | ขับ R-w90 B30 ซ้ำสองรอบเพื่อดูการกระจาย ผลอยู่ใน `repeat/R-w90_B30.txt` |

ใน `costmap.npz`:

- `cost` เป็นค่า 0–254: 254 = ห้ามผ่าน, 1–252 = มีราคา
- แถว 0 อยู่ล่างสุด
- `origin` คือมุมล่างซ้าย (m)
- `resolution` คือ 0.05 m

`pitch_deg` เป็นบวกเมื่อหัวหุ่นก้มตามแบบ ROS ตอนไต่ขึ้นจึงเป็นลบ รูปในโฟลเดอร์ `figs` พลิกเครื่องหมายให้แล้ว

อ่านใน Python:

```python
import numpy as np
z = np.load("plans/S1_G.costmap.npz")
cost, (x0, y0), res = z["cost"], z["origin"], float(z["resolution"])
xy = np.loadtxt("plans/S1_G.path.csv", delimiter=",", skiprows=1)
```

## track ที่เริ่มช้า (รู้แล้ว แก้แล้วสำหรับรอบหน้า)

18 จาก 90 ไฟล์ `drives/*.track.csv` แถวแรกอยู่ที่ t ≈ 2.0 s และหุ่นเคลื่อนไปแล้วถึง 0.94 m ก่อนแถวแรก
สาเหตุ: `drive_probe` ส่งเป้าทันทีที่เจอ action server ขณะที่ subscription ของ `/ground_truth/odom` ยังจับคู่ DDS ไม่เสร็จ
ผลที่ไม่กระทบ: เวลา ความชันสูงสุด และเลนใน `drives.csv` (ช่วงต้นเป็นทางราบ) · ที่กระทบ: เส้นทางในรูปขาดช่วงต้น
แก้แล้ว 21 พ.ย. (รอ ground truth ก่อนส่งเป้า) · ไฟล์ชุดนี้ยังไม่ได้รันใหม่

## รอบที่รันซ้ำ

มี 5 รอบที่ถูกยกเลิกภายใน 0.5–2.7 s หลังส่งเป้าหมาย ทั้งที่ planner มีเส้นทาง:
S2 B50, D0 B50, D-t13 G, E-D12 B50 และ E-110 B30

- log ที่เหลืออยู่ของ E-110 B30 บอกว่า controller หา transform map→odom ไม่ได้ เพราะช้ากว่า pose ของหุ่น 20 ms
- อีกสี่รอบ log ถูกเขียนทับไปแล้ว
- รันซ้ำทีละรอบแล้วถึงเป้าทุกรอบ ผ่านทางเดียวกับแผน บรรทัดใน `drives.txt` ลงท้ายด้วย `retried=1`
- ไม่ได้แก้ค่าพารามิเตอร์ใด
- ตอนนี้ `run_drive.sh` รันซ้ำเองเมื่อเจอข้อความนี้ และเก็บ log ทุกรอบไว้ที่ `/tmp/drive_<ฉาก>_<เงื่อนไข>.log`

R-w90 B30 ได้เวลาสองแบบ (28–29 s หรือ 42–45 s) ดูคำอธิบายใน RESULTS.md ข้อ 4.8

## ข้อความดิบ

ไฟล์ `planner.txt`, `drives.txt`, `cost_scale.txt` และ `inflation.txt` คือสิ่งที่สคริปต์พิมพ์ออกมาตรง ๆ
ไฟล์ CSV ข้างบนแปลงมาจากไฟล์เหล่านี้
