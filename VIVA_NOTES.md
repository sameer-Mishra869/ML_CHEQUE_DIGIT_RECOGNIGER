# VIVA NOTES — Case Study 148: Cheque Amount Digit Recognizer (Hinglish)

15 important viva questions aur unke simple Hinglish answers:

---

**Q1. Is project ka main business problem aur ML problem type kya hai?**  
**Ans:** Bank branch mein clerk ko handwritten cheque amounts padhne mein madad karne ke liye humne ek **Supervised Multi-Class Classification** model banaya hai. Input ek digit image hoti hai (0–9) aur output predicted digit ke saath uska confidence score (%) hota hai.

**Q2. Aapne `load_digits()` dataset hi kyun use kiya, aur real cheques se ismein kya farak hai?**  
**Ans:** `load_digits()` mein 1,797 clean handwritten digits (8×8, 0–16 values) hain jo fast prototype aur learning ke liye best hai. Lekin real cheques par watermark, guilloche lines, ink bleed aur multi-digit numbers (`25,400/-`) hote hain, jabki yeh dataset sirf isolated 8×8 single digits deta hai.

**Q3. `StandardScaler` ki jagah pixel values ko `16` se divide kyun kiya?**  
**Ans:** Kyunki saare 64 pixels already same physical scale `0–16` par hain. Agar hum `StandardScaler` lagate toh border ke zero-variance pixels par noise amplify ho sakta tha aur mean/std data par depend karta. `X / 16.0` deterministic hai aur training aur Streamlit app dono mein exact `[0, 1]` range deta hai.

**Q4. Scaling ko `Pipeline` ke andar rakhne ka kya fayda hai?**  
**Ans:** `Pipeline` ke andar `FunctionTransformer(scale_pixels)` rakhne se cross-validation mein zero data leakage hota hai, aur jab Streamlit app `digit_model.joblib` load karta hai toh scaling automatically apply ho jaati hai—separate scaler file save karne ki zaroorat nahi padti.

**Q5. Train-test split mein `stratify=y` aur `random_state=42` kyun use kiya?**  
**Ans:** `stratify=y` ensure karta hai ki 80% train (1,437 samples) aur 20% test (360 samples) dono mein har digit (0–9) ka proportion equal rahe. `random_state=42` se result reproducible rehta hai—har run mein exact wahi split milta hai.

**Q6. Model selection Test Accuracy se kyun nahi kiya, CV Accuracy se kyun kiya?**  
**Ans:** Agar hum test set dekh kar model choose karein toh test set par overfitting/data leakage ho jaata hai aur woh unbiased evaluation nahi rehta. Isliye humne strictly **5-fold Cross-Validation** (sirf training data par) se `SVC` (`99.16%` raw / `99.10%` calibrated) ko `KNN` (`98.75%`) ke upar select kiya.

**Q7. `SVC` mein `probability=True` ki jagah `CalibratedClassifierCV(..., ensemble=False)` kyun use kiya?**  
**Ans:** `SVC(probability=True)` andar hi libsvm ka hidden 5-fold calibration chalata hai jo slow aur less transparent hota hai. `CalibratedClassifierCV(SVC(...), cv=5, method="sigmoid", ensemble=False)` explicitly out-of-fold Platt sigmoid calibration karta hai aur `ensemble=False` sirf ek final base SVC fit karta hai, jisse prediction fast rehti hai.

**Q8. `SVC` vs `KNN` comparison mein final results kya aaye?**  
**Ans:** Calibrated SVC ne **99.10% CV accuracy** aur **98.61% test accuracy** (`4.13 ms` prediction time) diya, jabki Tuned KNN (`k=5, euclidean`) ne **98.75% CV accuracy** aur **98.33% test accuracy** (`15.80 ms`) diya. SVC zyada accurate bhi hai aur fast bhi.

**Q9. Uploaded photo ko 8×8 format mein kaise convert kiya gaya (`src/preprocess.py`)?**  
**Ans:** Pehle EXIF rotation fix kiya aur transparency white par flatten ki. Phir agar background light hai (paper), toh image invert ki taaki ink bright ho jaaye. Median filter se noise hata kar NumPy se **Otsu threshold** lagaya, digit ke bounding box par crop kiya, aspect ratio maintain karte hue **32×32 canvas** mein center kiya, aur har **4×4 block** ke ink pixels sum karke **8×8 (0–16)** array banaya.

**Q10. Otsu thresholding kya hota hai aur aapne bina OpenCV ke kaise implement kiya?**  
**Ans:** Otsu thresholding ek automatic global threshold dhoondhta hai jo foreground (ink) aur background ke beech **between-class variance** ko maximize kare. Humne isse pure **NumPy** (`np.histogram`, `np.cumsum`) se implement kiya hai.

**Q11. Agar koi clerk blank ya bahut noisy image upload kar de toh app kya karega?**  
**Ans:** `preprocess.py` contrast check karta hai (`max - min`, std) aur connected components count check karta hai. Blank ya random-noise images par woh fake prediction dene ke bajay `PreprocessingError` raise karta hai aur app clerk ko clear warning message dikhata hai.

**Q12. App mein 80% confidence threshold aur dual-clerk rule kyun lagaya hai?**  
**Ans:** Banking mein ek galat digit (`1` ko `7` ya `8` ko `1` padhna) bada financial nuksan kar sakta hai. Isliye `< 80%` confidence par `"Low confidence: check manually"` alert aata hai aur hamesha likha rehta hai: *"Cheque amounts must always be verified by a second clerk."*

**Q13. Error analysis mein sabse zyada kaunse digits confuse hue aur kyun?**  
**Ans:** Test set par Calibrated SVC se sirf 5 galatiyan huin: `8 → 1` (2 baar), `0 → 4` (1), `6 → 8` (1), aur `9 → 7` (1). 8×8 low resolution par jab `8` ke loops patle hote hain toh woh vertical `1` jaisa dikhta hai, aur closed `6` ka upar ka loop `8` jaisa lag sakta hai.

**Q14. Synthetic sample digits test karne par kya real observation mili?**  
**Ans:** Synthetic digits `0, 2, 3, 4, 5, 6, 7, 9` aur bada EXIF-rotated phone photo (`5`) sahi predict hue (`90.6%–99.9%`), aur blank/noisy images reject huin. Lekin synthetic `1` (`3` bana) aur `8` (`9` bana) galat predict hue, jo dikhata hai ki 8×8 benchmark model par domain shift ka asar padta hai.

**Q15. Is system ko real production bank branch ke liye kaise improve karenge?**  
**Ans:** (1) 28×28 ya 32×32 high-res real cheque digit dataset par **CNN** train karna, (2) Multi-digit amount box ko segment karke poora amount (`₹ 45,000/-`) padhna, aur (3) Low-confidence clerk corrections ko save karke model retrain karna.
