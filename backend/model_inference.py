"""
Module để load model và thực hiện inference nhận diện hư hỏng xe
"""
import os
import sys
import cv2
import numpy as np
import torch

# Thư mục gốc của project
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))

# Thêm đường dẫn detectron2 (nằm trong thư mục detectron2-model/detectron2)
detectron2_path = os.path.join(PROJECT_ROOT, 'detectron2-model', 'detectron2')
if detectron2_path not in sys.path:
    sys.path.insert(0, detectron2_path)

try:
    import detectron2
    from detectron2.utils.logger import setup_logger
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    from detectron2.utils.visualizer import Visualizer, ColorMode
    from detectron2.data import MetadataCatalog, DatasetCatalog
    from detectron2.data.datasets import register_coco_instances
    
    setup_logger()
except ImportError as e:
    # Hạn chế in Unicode trên Windows console để tránh lỗi 'charmap'
    raise


class CarDamageDetector:
    """Class để load model và thực hiện nhận diện hư hỏng xe"""
    
    def __init__(self):
        """Khởi tạo detector và load model"""
        # Model nhận diện vùng hư hỏng (damage)
        self.cfg = None
        self.predictor = None
        self.metadata = None

        # Model nhận diện các bộ phận xe (parts)
        self.parts_cfg = None
        self.parts_predictor = None
        self.parts_metadata = None

        self._setup_model()
    
    def _setup_model(self):
        """Thiết lập cấu hình và load model damage + (tùy chọn) model parts"""
        # Đường dẫn đến các file cần thiết (tính từ project root)
        base_dir = PROJECT_ROOT
        config_path = os.path.join(
            base_dir, 
            'detectron2-model', 
            'detectron2', 
            'configs', 
            'COCO-InstanceSegmentation', 
            'mask_rcnn_R_50_FPN_3x.yaml'
        )
        
        model_path = os.path.join(
            base_dir,
            'detectron2-model',
            'detectron2',
            'output',
            'model_final.pth'
        )
        
        # Model chuyên nhận diện bộ phận xe (train riêng với COCO_mul_val_annos.json)
        parts_model_path = os.path.join(
            base_dir,
            'detectron2-model',
            'detectron2',
            'output_parts',
            'model_final.pth'
        )
        
        dataset_dir = os.path.join(
            base_dir,
            'detectron2-model',
            'detectron2'
        )
        
        img_dir = os.path.join(dataset_dir, 'img')
        val_dir = os.path.join(dataset_dir, 'val')
        val_annos = os.path.join(val_dir, 'COCO_val_annos.json')
        mul_val_annos = os.path.join(val_dir, 'COCO_mul_val_annos.json')
        
        # Kiểm tra file tồn tại
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"Không tìm thấy file config: {config_path}\n"
                f"Vui lòng kiểm tra lại đường dẫn."
            )
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Không tìm thấy file model: {model_path}\n"
                f"Vui lòng đảm bảo model đã được train và lưu tại đúng vị trí."
            )
        
        # Đọc categories từ file JSON (dataset damage 1 class)
        import json
        with open(val_annos, 'r') as f:
            coco_data = json.load(f)
        
        # Lấy danh sách categories
        categories = coco_data.get('categories', [])
        category_names = [cat['name'] for cat in sorted(categories, key=lambda x: x['id'])]
        
        # Nếu không có categories trong JSON, dùng mặc định
        if not category_names:
            category_names = ["damage"]
        
        # Đăng ký dataset (cần để có metadata)
        # Xóa dataset cũ nếu đã tồn tại để tránh lỗi
        if "car_dataset_val" in DatasetCatalog.list():
            DatasetCatalog.remove("car_dataset_val")
        if "car_dataset_val" in MetadataCatalog.list():
            MetadataCatalog.remove("car_dataset_val")
        
        # Đăng ký dataset
        register_coco_instances(
            "car_dataset_val", 
            {}, 
            val_annos, 
            img_dir
        )
        
        # Cấu hình model
        self.cfg = get_cfg()
        self.cfg.merge_from_file(config_path)
        self.cfg.MODEL.WEIGHTS = model_path
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7
        self.cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(category_names)  # Số lượng classes
        self.cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Tạo predictor
        self.predictor = DefaultPredictor(self.cfg)
        
        # Tạo metadata object mới với thing_classes
        # Detectron2 không tự động tạo thing_classes từ COCO, nên phải set thủ công
        from detectron2.data import Metadata
        
        # Tạo metadata mới
        metadata_dict = {
            "thing_classes": category_names,
            "thing_colors": [(250, 50, 50)] * len(category_names)
        }
        
        # Set metadata vào MetadataCatalog
        metadata_obj = MetadataCatalog.get("car_dataset_val")
        for key, value in metadata_dict.items():
            setattr(metadata_obj, key, value)
        
        self.metadata = metadata_obj

        # =======================
        # Thiết lập model PARTS
        # =======================
        # Model này dùng anot trong COCO_mul_val_annos.json để nhận diện:
        # headlamp, rear_bumper, door, hood, front_bumper
        if os.path.exists(mul_val_annos) and os.path.exists(parts_model_path):
            with open(mul_val_annos, 'r') as f:
                mul_coco_data = json.load(f)

            mul_categories = mul_coco_data.get('categories', [])
            parts_category_names = [
                cat['name'] for cat in sorted(mul_categories, key=lambda x: x['id'])
            ]

            from detectron2.data import Metadata

            # Đăng ký dataset parts (nếu chưa có)
            if "car_parts_val" in DatasetCatalog.list():
                DatasetCatalog.remove("car_parts_val")
            if "car_parts_val" in MetadataCatalog.list():
                MetadataCatalog.remove("car_parts_val")

            register_coco_instances(
                "car_parts_val",
                {},
                mul_val_annos,
                img_dir,
            )

            self.parts_cfg = get_cfg()
            self.parts_cfg.merge_from_file(config_path)
            self.parts_cfg.MODEL.WEIGHTS = parts_model_path
            self.parts_cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
            self.parts_cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(parts_category_names)
            self.parts_cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

            self.parts_predictor = DefaultPredictor(self.parts_cfg)

            parts_metadata_obj = MetadataCatalog.get("car_parts_val")
            setattr(parts_metadata_obj, "thing_classes", parts_category_names)
            setattr(parts_metadata_obj, "thing_colors", [(50, 200, 250)] * len(parts_category_names))
            self.parts_metadata = parts_metadata_obj
        else:
            # Không bắt buộc phải có model parts – nếu thiếu thì chỉ bỏ qua, app vẫn chạy với tên bộ phận "Không xác định".
            self.parts_cfg = None
            self.parts_predictor = None
            self.parts_metadata = None

    @staticmethod
    def _iou(box_a, box_b):
        """Tính IoU giữa 2 bbox dạng [x1, y1, x2, y2]."""
        xA = max(box_a[0], box_b[0])
        yA = max(box_a[1], box_b[1])
        xB = min(box_a[2], box_b[2])
        yB = min(box_a[3], box_b[3])

        inter_w = max(0.0, xB - xA)
        inter_h = max(0.0, yB - yA)
        inter_area = inter_w * inter_h

        if inter_area <= 0:
            return 0.0

        box_a_area = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        box_b_area = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        union = box_a_area + box_b_area - inter_area
        if union <= 0:
            return 0.0
        return inter_area / union
    
    def detect_damage(self, image, confidence_threshold=0.7):
        """
        Nhận diện hư hỏng trong ảnh
        
        Args:
            image: Ảnh đầu vào (numpy array, BGR format)
            confidence_threshold: Ngưỡng độ tin cậy (0-1)
        
        Returns:
            result_image: Ảnh đã vẽ bounding boxes và masks
            num_damages: Số lượng hư hỏng phát hiện được
            damage_info: Danh sách thông tin chi tiết về các hư hỏng
        """
        # Cập nhật ngưỡng cho model DAMAGE
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = confidence_threshold
        self.predictor = DefaultPredictor(self.cfg)
        
        # Chạy inference
        outputs = self.predictor(image)
        
        # Lọc các detection theo confidence threshold
        instances = outputs["instances"]
        scores = instances.scores.cpu().numpy()
        valid_indices = scores >= confidence_threshold
        filtered_instances = instances[valid_indices]
        
        # Đếm số lượng hư hỏng
        num_damages = len(filtered_instances)
        
        # Lấy thông tin chi tiết
        damage_info = []
        if num_damages > 0:
            # Bbox damage ở dạng [x1, y1, x2, y2]
            damage_boxes_xyxy = filtered_instances.pred_boxes.tensor.cpu().numpy()
            scores = filtered_instances.scores.cpu().numpy()
            class_ids = filtered_instances.pred_classes.cpu().numpy()

            # Nếu có model PARTS thì chạy thêm để lấy bbox + tên bộ phận
            parts_boxes_xyxy = None
            parts_class_ids = None
            parts_classes = []

            if self.parts_predictor is not None and self.parts_metadata is not None:
                parts_outputs = self.parts_predictor(image)
                parts_instances = parts_outputs["instances"]
                parts_scores = parts_instances.scores.cpu().numpy()
                valid_parts_indices = parts_scores >= 0.5
                parts_instances = parts_instances[valid_parts_indices]

                if len(parts_instances) > 0:
                    parts_boxes_xyxy = parts_instances.pred_boxes.tensor.cpu().numpy()
                    parts_class_ids = parts_instances.pred_classes.cpu().numpy()
                    parts_classes = getattr(self.parts_metadata, "thing_classes", [])

            for i in range(num_damages):
                box = damage_boxes_xyxy[i]
                score = scores[i]

                # Mặc định nếu không tìm được khớp bộ phận
                part_name = "Không xác định"

                # Tìm bộ phận có IoU lớn nhất với bbox damage
                if parts_boxes_xyxy is not None and parts_class_ids is not None and len(parts_boxes_xyxy) > 0:
                    best_iou = 0.0
                    best_part_idx = -1
                    for j, part_box in enumerate(parts_boxes_xyxy):
                        iou_val = self._iou(box, part_box)
                        if iou_val > best_iou:
                            best_iou = iou_val
                            best_part_idx = j

                    # Ngưỡng IoU để coi như cùng bộ phận (có thể chỉnh 0.2–0.5 tùy nhu cầu)
                    if best_part_idx >= 0 and best_iou >= 0.3:
                        part_class_id = int(parts_class_ids[best_part_idx])
                        if 0 <= part_class_id < len(parts_classes):
                            part_name = parts_classes[part_class_id]

                damage_info.append({
                    # Chuyển bbox về [x, y, w, h] như cũ cho phần app.py sử dụng
                    'bbox': [
                        float(box[0]),
                        float(box[1]),
                        float(box[2] - box[0]),
                        float(box[3] - box[1]),
                    ],
                    'confidence': float(score),
                    'part': part_name,
                })
        
        # Vẽ kết quả
        visualizer = Visualizer(
            image[:, :, ::-1],  # Chuyển BGR sang RGB
            metadata=self.metadata,
            scale=1.0,
            instance_mode=ColorMode.IMAGE_BW
        )
        
        # Vẽ predictions
        vis_output = visualizer.draw_instance_predictions(
            filtered_instances.to("cpu")
        )
        
        result_image = vis_output.get_image()[:, :, ::-1]  # Chuyển RGB sang BGR
        
        return result_image, num_damages, damage_info


if __name__ == "__main__":
    # Test code đơn giản, tránh in Unicode để không bị lỗi 'charmap' trên Windows.
    detector = CarDamageDetector()
    # Nếu tới đây không lỗi là model đã load thành công.
    pass