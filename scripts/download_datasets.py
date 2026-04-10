import os
import gdown

def download_datasets():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)

    print("Downloading Classification Dataset...")
    cls_url = "https://drive.google.com/drive/folders/1nn1vqsh8juhafkJcleembrjQ9EqtIoMh"
    cls_output = os.path.join(data_dir, "classification_dataset")
    if not os.path.exists(cls_output):
        try:
            gdown.download_folder(cls_url, output=cls_output, quiet=False, use_cookies=False)
        except Exception as e:
            print(f"Failed to download classification dataset: {e}")
    else:
        print("Classification dataset already exists.")

    print("Downloading Object Detection Dataset...")
    det_url = "https://drive.google.com/drive/folders/114wV_igIhWldcG0HftNIZZsivrs8G22p"
    det_output = os.path.join(data_dir, "object_detection_dataset")
    if not os.path.exists(det_output):
        try:
            gdown.download_folder(det_url, output=det_output, quiet=False, use_cookies=False)
        except Exception as e:
            print(f"Failed to download object detection dataset: {e}")
    else:
        print("Object detection dataset already exists.")

if __name__ == "__main__":
    download_datasets()
