<div align="center">

# 🖼️ CIFAR-10 Image Classifier

**یک شبکه‌ی عصبی کانولوشنی سبک و تمیز با PyTorch برای دسته‌بندی تصاویر CIFAR-10**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-74.71%25-2ea44f)
![Params](https://img.shields.io/badge/Parameters-~73K-blueviolet)

</div>

---

## ✨ درباره‌ی پروژه

این پروژه یک مدل **CNN** سه‌بلوکی است که تصاویر رنگی ۳۲×۳۲ را در **۱۰ کلاس** دسته‌بندی می‌کند. با تنها حدود **۷۳ هزار پارامتر**، مدل روی داده‌ی تست به دقت **٪۷۴٫۷۱** می‌رسد و در پایان به‌صورت **TorchScript** خروجی گرفته می‌شود تا بدون نیاز به کد کلاس مدل قابل استفاده باشد.

| ✈️ airplane | 🚗 automobile | 🐦 bird | 🐱 cat | 🦌 deer |
|:---:|:---:|:---:|:---:|:---:|
| 🐶 **dog** | 🐸 **frog** | 🐴 **horse** | 🚢 **ship** | 🚚 **truck** |

---

## 📊 نتایج

| معیار | مقدار |
|:---|:---:|
| 🎯 دقت روی داده‌ی تست | **74.71%** |
| 📉 Loss تست | 0.7760 |
| 🏆 بهترین Loss اعتبارسنجی | 0.6866 (ایپاک ۳۱) |
| 🔁 Loss آموزش در پایان | 0.3233 |
| ⚙️ تعداد پارامترها | ~72,954 |

---

## 🧠 معماری مدل

```mermaid
flowchart LR
    A["Input<br/>3×32×32"] --> B["Block 1<br/>16 ch · 16×16"]
    B --> C["Block 2<br/>32 ch · 8×8"]
    C --> D["Block 3<br/>64 ch · 4×4"]
    D --> E["Global<br/>AvgPool"]
    E --> F["Linear<br/>64 → 10"]
```

هر بلوک از این لایه‌ها تشکیل شده است:

```
Conv2d(3×3) → Conv2d(3×3) → BatchNorm2d → ReLU → MaxPool2d(2×2)
```

استفاده از `AdaptiveAvgPool2d` به‌جای لایه‌های Fully-Connected بزرگ، تعداد پارامترها را بسیار کم نگه می‌دارد.

---

## ⚙️ تنظیمات آموزش

| پارامتر | مقدار |
|:---|:---:|
| بهینه‌ساز | Adam |
| نرخ یادگیری | 0.001 |
| تابع هزینه | CrossEntropyLoss |
| اندازه‌ی Batch | 128 |
| تعداد ایپاک | 35 |
| تقسیم داده | 40,000 آموزش · 10,000 اعتبارسنجی · 10,000 تست |
| نرمال‌سازی | mean `(0.4914, 0.4822, 0.4465)` · std `(0.2470, 0.2435, 0.2616)` |
| سخت‌افزار | Google Colab · NVIDIA T4 |

---

## 📁 ساختار پروژه

```
.
├── torch_cifar10.ipynb   # نوت‌بوک اصلی: داده، مدل، آموزش و ارزیابی
├── weights.pt            # مدل خروجی‌گرفته‌شده با TorchScript
├── image.png             # یک تصویر نمونه از داده‌ی تست
└── README.md
```

---

## 🚀 شروع سریع

### ۱. نصب پیش‌نیازها

```bash
pip install torch torchvision matplotlib pillow
```

### ۲. اجرای نوت‌بوک

نوت‌بوک را در **Google Colab** یا **Jupyter** باز کنید و سلول‌ها را به ترتیب اجرا کنید. دیتاست CIFAR-10 به‌طور خودکار دانلود می‌شود.

### ۳. پیش‌بینی با مدل آماده

```python
import torch
from PIL import Image
from torchvision import transforms

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

model = torch.jit.load("weights.pt", map_location="cpu")
model.eval()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])

image = transform(Image.open("image.png").convert("RGB")).unsqueeze(0)

with torch.no_grad():
    prediction = model(image).argmax(dim=1).item()

print(f"Predicted: {classes[prediction]}")  # → dog
```

---

## 🔮 ایده‌هایی برای بهبود

نمودار Loss نشان می‌دهد Loss آموزش مدام کم می‌شود، اما Loss اعتبارسنجی از حدود ایپاک ۱۳ در محدوده‌ی ۰٫۷ ثابت می‌ماند؛ یعنی مدل کمی دچار **بیش‌برازش (Overfitting)** شده است. چند قدم بعدی پیشنهادی:

- 🔄 **Data Augmentation** مثل `RandomCrop` و `RandomHorizontalFlip`
- ➕ افزودن `BatchNorm` و `ReLU` بین دو کانولوشن هر بلوک
- 📉 استفاده از **LR Scheduler** (مثلاً `CosineAnnealingLR`)
- 💧 افزودن **Dropout** و **Early Stopping** بر اساس Loss اعتبارسنجی
- 💾 ذخیره‌ی بهترین مدل به‌جای مدل ایپاک آخر
- 🛠️ اصلاح تشخیص دستگاه به `cuda.is_available()` (همراه با پرانتز)

---

<div align="center">

ساخته‌شده با ❤️ و PyTorch

⭐ اگر این پروژه برایتان مفید بود، به آن ستاره بدهید!

</div>
