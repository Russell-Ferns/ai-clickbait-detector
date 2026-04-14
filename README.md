-->The Problem
The internet is flooded with clickbait, making it harder than ever to find actual, high-quality information. I wanted to see if I could build an AI to automatically filter out the noise.

-->The Solution 
Over the weekend, I built and deployed an end-to-end Machine Learning web app that analyses article headlines in real-time and classifies them as "Legitimate News" or "Clickbait" with over 98% confidence.

-->The Tech Stack (Under the Hood)
📊 Data Prep: Ingested and merged multiple raw Kaggle datasets using Pandas to create a clean, balanced training set of over 25,000 text examples.🧠 The AI Model: Fine-tuned a pre-trained DistilBERT Transformer model from Hugging Face for sequence classification. ⚡ Hardware Optimization: Handled the heavy computational lifting locally on an NVIDIA RTX 3050, utilizing mixed-precision training (FP16) to drastically reduce training time. 💻 The Frontend: Wrapped the final model in an interactive, user-friendly UI using Streamlit.

-->The Learnings (Biggest Takeaway)
The biggest challenge wasn't actually writing the code—it was understanding the hardware bottlenecks. Shifting from CPU training to a GPU with FP16 mixed-precision taught me a ton about resource optimization and how physical hardware impacts AI development.