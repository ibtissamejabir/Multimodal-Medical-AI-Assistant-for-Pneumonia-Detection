# Multimodal Medical AI Assistant for Pneumonia Detection

A deep learning diagnostic pipeline that integrates chest X-ray images and radiology reports using contrastive alignment (InfoNCE loss), cross-attention fusion, and Grad-CAM explainability for pneumonia detection.

---

## 🎥 System Demonstration

<video src="https://github.com/user-attachments/assets/f0fe1278-8d14-4fc3-bd3f-5e31e0529b78" controls="controls" style="max-width: 100%;">
  Your browser does not support the video tag.
</video>

---

## 🔬 Key Features & Architecture

* **Visual Backbone:** DenseNet121 pretrained feature extractor for radiological imaging.
* **Textual Backbone:** BioBERT encoder for clinical text analysis.
* **Multimodal Alignment & Fusion:** Cross-attention mechanics paired with contrastive alignment (InfoNCE loss).
* **Explainable AI (XAI):** Integrated Grad-CAM visualization for diagnostic interpretability.
* **Performance:** Graduated with an evaluation score of **86/100**.

---

## 📄 Documentation

- ## 📄 Research Documentation

* 📄 **Thesis Paper:** [Read / Download Thesis Document](docs/jabir_ibtissame_final%20Thesis.docx)
---

## 🛠️ Requirements & Installation

```bash
git clone [https://github.com/ibtissamejabir/Multimodal-Medical-AI-Assistant-for-Pneumonia-Detection.git](https://github.com/ibtissamejabir/Multimodal-Medical-AI-Assistant-for-Pneumonia-Detection.git)
cd Multimodal-Medical-AI-Assistant-for-Pneumonia-Detection
pip install -r requirements.txt
