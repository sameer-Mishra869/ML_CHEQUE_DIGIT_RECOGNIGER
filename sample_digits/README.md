# Sample Digits Notice (Synthetic Test Inputs)

All images inside `sample_digits/` are **SYNTHETIC** test images generated programmatically in dark-ink-on-light-paper style to verify the preprocessing pipeline and Streamlit app:

- `synthetic_digit_0.png` through `synthetic_digit_9.png`: Synthetic `200×200` dark-ink digits on warm off-white paper.
- `synthetic_phone_photo_digit_5.jpg`: Synthetic `1200×1600` phone-style JPEG photo with uneven lighting vignette, grain, and an EXIF orientation tag (`6`) to verify EXIF transposition and large-image scaling.
- `synthetic_blank_page.png`: Synthetic blank paper crop to verify blank-image rejection.
- `synthetic_noisy_static.png`: Synthetic random static image to verify noisy/unreadable-image rejection.
