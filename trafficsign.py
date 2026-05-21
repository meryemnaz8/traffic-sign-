# KESME İŞLEMİ VE MORFOLOJİK İŞLELER EKLENMEDİ



import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
import cv2
import numpy as np
from ultralytics import YOLO
import json
import time
from sklearn.metrics import pairwise_distances

########################################## YOLO ve Derinlik Tabanlı Trafik Levhası Yayıncısı ##########################################
class YoloDepthPublisher(Node):
    def __init__(self):
        super().__init__('yolo_depth_publisher')

        # --- GÖRSELLEŞTİRME ANAHTARLARI ---
        self.enable_main_display = True    # Ana kamera ve derinlik pencerelerini göster/gizle
        self.enable_debug_windows = True  # Algoritma adımlarını gösteren pencereleri göster/gizle
        
        # YOLO modelini yükle
        self.model = YOLO("/home/tezcan/Downloads/best.pt")
        self.get_logger().info("YOLO modeli yüklendi (conf >= 0.7).")

        # Son alınan veriler
        self.latest_depth = None
        self.depth_viz = None
        self.last_published_sign_info = {}
        self.rgb_w = None
        self.rgb_h = None
        
        # --- Kararlılık Filtresi ve Takip Parametreleri ---
        self.confirmation_threshold = 4  # <<<<<<<<<<Bir tespiti yayınlamak için gereken ardışık kare sayısı>>>>>>>>>>
        self.tracked_signs = {}
        self.next_sign_id = 0
        self.max_distance_px = 75        # <<<<<<<<<<Levhalar arasındaki maksimum mesafe (piksel cinsinden)>>>>>>>>>>
        self.tracker_cleanup_s = 2.0     # <<<<<<<<<<Bir levhanın listeden silinmesi için geçmesi gereken saniye>>>>>>>>>>
        self.time_threshold_s = 8.0      # <<<<<<<<<<Aynı onaylanmış levhayı tekrar yayınlama eşiği (saniye)>>>>>>>>>>
        
        # Yön tespiti için parametreler ve haritalar
        self.direction_classes = {
            "saga_donulmez", "sola_donulmez", "soldan_gidiniz", "sagdan_gidiniz",
            "ileriden_sola_mecburi_yon", "ileriden_saga_mecburi_yon",
            "saga_mecburi_yon", "sola_mecburi_yon",
            "ileri_ve_saga_mecburi_yon", "ileri_ve_sola_mecburi_yon"
        }
        self.sign_correction_map = {
            "sola_donulmez":    {"SOL": "sola_donulmez", "SAĞ": "saga_donulmez"}, "saga_donulmez":    {"SOL": "sola_donulmez", "SAĞ": "saga_donulmez"},
            "soldan_gidiniz":   {"SOL": "soldan_gidiniz", "SAĞ": "sagdan_gidiniz"}, "sagdan_gidiniz":   {"SOL": "soldan_gidiniz", "SAĞ": "sagdan_gidiniz"},
            "ileriden_sola_mecburi_yon": {"SOL": "ileriden_saga_mecburi_yon", "SAĞ": "ileriden_sola_mecburi_yon"}, "ileriden_saga_mecburi_yon": {"SOL": "ileriden_saga_mecburi_yon", "SAĞ": "ileriden_sola_mecburi_yon"},
            "sola_mecburi_yon": {"SOL": "sola_mecburi_yon", "SAĞ": "saga_mecburi_yon"}, "saga_mecburi_yon": {"SOL": "sola_mecburi_yon", "SAĞ": "saga_mecburi_yon"},
            "ileri_ve_sola_mecburi_yon": {"SOL": "ileri_ve_saga_mecburi_yon", "SAĞ": "ileri_ve_sola_mecburi_yon"}, "ileri_ve_sola_mecburi_yon": {"SOL": "ileri_ve_saga_mecburi_yon", "SAĞ": "ileri_ve_sola_mecburi_yon"},
        }
        self.pixel_threshold = 0.02 # <<<<<<<<<<Yön tespiti için ağırlık merkezi ofset eşiği>>>>>>>>>>
        
        # Abonelikler ve Yayıncı
        self.create_subscription(Image, '/camera/camera/depth/image_rect_raw', self.depth_cb, 10)
        self.create_subscription(Image, '/camera/camera/color/image_raw', self.rgb_cb, 10)
        self.pub = self.create_publisher(String, '/astrid/perception/traffic_sign', 10)

        self.get_logger().info("YoloDepthPublisher başlatıldı. Ana Ekran: {}, Debug Ekranları: {}".format(self.enable_main_display, self.enable_debug_windows))

    ########################################### Derinlik verisini işleme fonksiyonu ##########################################
    def depth_cb(self, msg: Image):
        try:
            if msg.encoding == '16UC1':
                depth_raw = np.frombuffer(msg.data, dtype=np.uint16).reshape((msg.height, msg.width))
                depth_m = depth_raw.astype(np.float32) / 1000.0
            elif msg.encoding == '32FC1':
                depth_m = np.frombuffer(msg.data, dtype=np.float32).reshape((msg.height, msg.width))
            else:
                self.get_logger().error(f"Desteklenmeyen depth formatı: {msg.encoding}")
                return
            self.latest_depth = depth_m
            
            if self.enable_main_display:
                depth_norm = cv2.normalize(depth_m, None, 0, 255, cv2.NORM_MINMAX)
                depth_u8 = depth_norm.astype(np.uint8)
                self.depth_viz = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)
        except Exception as e:
            self.get_logger().error(f"Depth okunamadı: {e}")
            self.latest_depth = None
            self.depth_viz = None

  

########################################## Özel Tabela İşleme Fonksiyonu ##########################################


    def process_special_sign(self, frame_bgr, box, name):
            try:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                # 1. ADIM: Kırpma işlemi SONDAN başa alındığı için, burada her zaman tabelanın TAMAMI kullanılır.
                sign_roi = frame_bgr[y1:y2, x1:x2]
    
                if sign_roi.size == 0:
                    return None
    
                final_mask_for_moments = None
                hsv_roi = cv2.cvtColor(sign_roi, cv2.COLOR_BGR2HSV)
    
                # 2. ADIM: Bu bölümdeki kırmızı/mavi filtreleme mantığı TAMAMEN AYNI KALDI.
                # Sadece artık tam ROI üzerinde çalışıyorlar.
                if name in {"saga_donulmez", "sola_donulmez"}:
                    self.get_logger().debug(f"'{name}' için Kırmızı Filtre kullanılıyor.")
                    lower_red1 = np.array([0, 120, 70])
                    upper_red1 = np.array([10, 255, 255])
                    lower_red2 = np.array([170, 120, 70])
                    upper_red2 = np.array([180, 255, 255])
                    red_mask_raw = cv2.bitwise_or(cv2.inRange(hsv_roi, lower_red1, upper_red1), cv2.inRange(hsv_roi, lower_red2, upper_red2))
                    contours, _ = cv2.findContours(red_mask_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not contours: return None
                    largest_contour = max(contours, key=cv2.contourArea)
                    outer_mask = np.zeros(sign_roi.shape[:2], dtype=np.uint8)
                    cv2.drawContours(outer_mask, [largest_contour], -1, 255, -1)
                    clean_red_mask = red_mask_raw.copy()
                    clean_red_mask[outer_mask == 0] = 0
                    final_mask_for_moments = cv2.bitwise_not(clean_red_mask)
    
                    if self.enable_debug_windows:
                        cv2.imshow("[DEBUG] Kirmizi - 1 (Ham)", red_mask_raw)
                        cv2.imshow("[DEBUG] Kirmizi - 2 (Temiz)", clean_red_mask)
                        cv2.imshow("[DEBUG] Kirmizi - 3 (Nihai)", final_mask_for_moments)
                else:
                    self.get_logger().debug(f"'{name}' için Mavi Filtre kullanılıyor.")
                    blue_mask = cv2.inRange(hsv_roi, (90, 40, 40), (140, 255, 255)) | cv2.inRange(hsv_roi, (190, 40, 40), (260, 255, 255))
                    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not contours: return None
    
                    largest_contour = max(contours, key=cv2.contourArea)
                    outer_mask = np.zeros_like(blue_mask)
                    cv2.drawContours(outer_mask, [largest_contour], -1, 255, -1)
    
                    cleaned_mask = blue_mask.copy()
                    cleaned_mask[outer_mask == 0] = 255
                    final_mask_for_moments =  cleaned_mask
                    if self.enable_debug_windows:
                        cv2.imshow("[DEBUG] Mavi - 1 (Ham Maske)", blue_mask)
                        cv2.imshow("[DEBUG] Mavi - 2 (Temizlenmis Maske)", cleaned_mask)
                        cv2.imshow("[DEBUG] Mavi - 3 (Nihai Moment Maskesi)", final_mask_for_moments)
    
                if final_mask_for_moments is None:
                    return None
    
                # 3. ADIM: KIRPMA İŞLEMİ BURAYA TAŞINDI.
                # Artık orijinal görüntü yerine, temizlenmiş 'final_mask_for_moments' kırpılıyor.
                mask_to_analyze = None
                top_half_signs = {"sola_donulmez", "saga_donulmez", "ileriden_sola_mecburi_yon", "ileriden_saga_mecburi_yon"}
                if name in top_half_signs:
                    self.get_logger().debug(f"'{name}' için temizlenmiş maskenin üst yarısı kullanılıyor.")
                    h = final_mask_for_moments.shape[0]
                    y_mid = h // 2
                    mask_to_analyze = final_mask_for_moments[0:y_mid, :] # Maskenin üst yarısını al
                else:
                    self.get_logger().debug(f"'{name}' için temizlenmiş maskenin tamamı kullanılıyor.")
                    mask_to_analyze = final_mask_for_moments # Maskenin tamamını kullan
    
                # 4. ADIM: Momentler, artık potansiyel olarak kırpılmış olan 'mask_to_analyze' üzerinden hesaplanır.
                if mask_to_analyze.size == 0:
                    return None
                M = cv2.moments(mask_to_analyze)
                if M["m00"] == 0:
                    return None
                cX = int(M["m10"] / M["m00"])
                # Merkez hesaplaması, analizi yapılan maskenin (kırpılmış veya tam) genişliğine göre güncellendi.
                roi_center_x = mask_to_analyze.shape[1] // 2 
                normalized_offset = (cX - roi_center_x) / (mask_to_analyze.shape[1] / 2)
    
                if normalized_offset < -self.pixel_threshold:
                    return "SOL"
                elif normalized_offset > self.pixel_threshold:
                    return "SAĞ"
                else:
                    return None
            except Exception as e:
                self.get_logger().error(f"Yön tespiti hatası: {e}")
                return None


    ############################################ Çakışan Kutuları Filtreleme Fonksiyonu ##########################################
    def filter_overlapping_boxes(self, boxes, iou_threshold=0.3):
        if len(boxes) == 0:
            return []
            
        boxes_array = np.array([b.xyxy[0].cpu().numpy() for b in boxes])
        confidences = np.array([b.conf[0].item() for b in boxes])
        order = confidences.argsort()[::-1]
        keep = []
        
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(boxes_array[i, 0], boxes_array[order[1:], 0])
            yy1 = np.maximum(boxes_array[i, 1], boxes_array[order[1:], 1])
            xx2 = np.minimum(boxes_array[i, 2], boxes_array[order[1:], 2])
            yy2 = np.minimum(boxes_array[i, 3], boxes_array[order[1:], 3])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            
            intersection = w * h
            area_i = (boxes_array[i, 2] - boxes_array[i, 0]) * (boxes_array[i, 3] - boxes_array[i, 1])
            area_j = (boxes_array[order[1:], 2] - boxes_array[order[1:], 0]) * (boxes_array[order[1:], 3] - boxes_array[order[1:], 1])
            
            iou = intersection / (area_i + area_j - intersection)
            
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
            
        return [boxes[i] for i in keep]

    ########################################## Çelişkili İşaretleri Kontrol Etme Fonksiyonu ##########################################
    def is_conflicting_signs(self, sign_list):
        current_sign_names = [s[0] for s in sign_list]
        direction_pairs = [("soldan_gidiniz","sagdan_gidiniz"),("sola_donulmez","saga_donulmez"),("ileriden_sola_mecburi_yon","ileriden_saga_mecburi_yon"),("sola_mecburi_yon","saga_mecburi_yon"),("ileri_ve_sola_mecburi_yon","ileri_ve_saga_mecburi_yon")]
        for a, b in direction_pairs:
            if a in current_sign_names and b in current_sign_names:
                return True
        return False

    ########################################### RGB Görüntü İşleme Fonksiyonu ##########################################
    def rgb_cb(self, msg: Image):
        if self.latest_depth is None:
            return
            
        try:
            if msg.encoding == 'rgb8':
                rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
                frame_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            elif msg.encoding == 'bgr8':
                frame_bgr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            else:
                frame_bgr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))
                if frame_bgr.shape[2] > 3:
                    frame_bgr = frame_bgr[:, :, :3]
        except Exception as e:
            self.get_logger().error(f"RGB okunamadı: {e}")
            return

        self.rgb_h, self.rgb_w = frame_bgr.shape[:2]
        current_time = time.time()
        results = self.model(frame_bgr, device='cpu', imgsz=640, conf=0.7, iou=0.5) #<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

        # 1. Mevcut karedeki tespitleri hazırla
        current_detections = []
        filtered_boxes = self.filter_overlapping_boxes(results[0].boxes)
        for box in filtered_boxes:
            x_c, y_c = box.xywh[0][:2].cpu().numpy()
            name = self.model.names[int(box.cls[0].item())]
            if name in self.direction_classes:
                direction = self.process_special_sign(frame_bgr, box, name)
                if direction:
                    name = self.sign_correction_map.get(name, {}).get(direction, name)
            current_detections.append({'pos': (x_c, y_c), 'name': name, 'box': box})

        # 2. Eşleştirme
        unmatched_detections = list(range(len(current_detections)))
        if len(self.tracked_signs) > 0 and len(current_detections) > 0:
            tracked_positions = np.array([t['pos'] for t in self.tracked_signs.values()])
            current_positions = np.array([d['pos'] for d in current_detections])
            distances = pairwise_distances(tracked_positions, current_positions)
            used_detections = set()
            for track_idx, track_id in enumerate(self.tracked_signs.keys()):
                dists = distances[track_idx]
                dists[list(used_detections)] = np.inf
                if np.all(dists == np.inf):
                    continue
                det_idx = np.argmin(dists)
                if dists[det_idx] < self.max_distance_px:
                    detection = current_detections[det_idx]
                    if self.tracked_signs[track_id]['name'] == detection['name']:
                        self.tracked_signs[track_id]['count'] += 1
                    else:
                        self.tracked_signs[track_id]['name'] = detection['name']
                        self.tracked_signs[track_id]['count'] = 1
                    self.tracked_signs[track_id]['pos'] = detection['pos']
                    self.tracked_signs[track_id]['last_seen'] = current_time
                    used_detections.add(det_idx)
                    if det_idx in unmatched_detections:
                        unmatched_detections.remove(det_idx)

        # 3. Yeni tabelaları takibe ekle
        for det_idx in unmatched_detections:
            detection = current_detections[det_idx]
            self.tracked_signs[self.next_sign_id] = {'pos': detection['pos'], 'name': detection['name'], 'count': 1, 'last_seen': current_time}
            self.next_sign_id += 1

        # 4. Yayınlanacak levhaları belirle
        signs_to_publish_info = []
        for track_id, track_data in self.tracked_signs.items():
            if track_data['count'] >= self.confirmation_threshold:
                if track_id in self.last_published_sign_info and (current_time - self.last_published_sign_info[track_id]) < self.time_threshold_s:
                    continue
                dh, dw = self.latest_depth.shape
                sx, sy = dw / float(self.rgb_w), dh / float(self.rgb_h)
                x_c, y_c = track_data['pos']
                xd, yd = int(x_c * sx), int(y_c * sy)
                if not (0 <= xd < dw and 0 <= yd < dh):
                    continue
                dist = float(self.latest_depth[yd, xd])
                published_dist = dist +1.055
                if np.isfinite(dist) and 0.01 < published_dist <= 12.0:
                    signs_to_publish_info.append([track_data['name'], round(published_dist, 2), track_id])

        # 5. Yayınla
        if signs_to_publish_info:
            if not self.is_conflicting_signs(signs_to_publish_info):
                data_to_publish = [[s[0], s[1]] for s in signs_to_publish_info]
                msg_out = String()
                msg_out.data = json.dumps(data_to_publish)
                self.pub.publish(msg_out)
                self.get_logger().info(f"YAYINLANDI: {data_to_publish}")
                for _, _, track_id in signs_to_publish_info:
                    self.last_published_sign_info[track_id] = current_time
            else:
                 self.get_logger().warn(f"Çelişkili onaylanmış işaretler tespit edildi, yayın yapılmıyor.")

        # 6. Eski takipçileri temizle
        expired_ids = [tid for tid, tdata in self.tracked_signs.items() if current_time - tdata['last_seen'] > self.tracker_cleanup_s]
        for tid in expired_ids:
            if tid in self.tracked_signs:
                del self.tracked_signs[tid]
            if tid in self.last_published_sign_info:
                del self.last_published_sign_info[tid]

        # 7. Görselleştirme
        if self.enable_main_display:
            vis_rgb = results[0].plot()
            for track_id, data in self.tracked_signs.items():
                x, y = data['pos']
                label = f"ID:{track_id} {data['name']} [{data['count']}]"
                color = (0, 255, 0) if data['count'] >= self.confirmation_threshold else (0, 255, 255)
                cv2.putText(vis_rgb, label, (int(x), int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.imshow("YOLO RGB with Tracker", vis_rgb)
            #if self.depth_viz is not None:
             #   depth_show = cv2.resize(self.depth_viz, (self.rgb_w, self.rgb_h))
              #  cv2.imshow("Depth Image", depth_show)
        
        if self.enable_main_display or self.enable_debug_windows:
            cv2.waitKey(1)

####################################################################################
def main(args=None):
    rclpy.init(args=args)
    node = YoloDepthPublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
