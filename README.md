# Medical Chatbot using Retrieval-Augmented Generation (RAG)  
### Local LLM • Pinecone • Docker • AWS EC2/ECR • CI/CD with GitHub Actions


**Author  :** Ramkrishna Rathore  
**Email   :** ramkrishna.ds.iitkgp@gmail.com  
**LinkedIn:** https://www.linkedin.com/in/ramkrishna-rathore-1a843b22a/

---

## Overview

This project is a **Medical Question Answering Chatbot** built using a **Retrieval-Augmented Generation (RAG)** pipeline.  
It answers medical queries strictly based on verified medical documents by combining **vector search** and a **local Large Language Model (LLM)**.

The system is designed to reduce hallucinations and improve factual accuracy by grounding responses in retrieved document context.

---

## Problem Statement

Medical information is often spread across large documents, making it difficult to retrieve precise and trustworthy answers efficiently.  
This project addresses the problem by building a **document-grounded medical chatbot** that retrieves relevant information before generating responses.

---



Tech Stack Used -
-Python
-LangChain
-Flask
-Pinecone
-Hugging Face (Local LLM)
-Docker
-AWS (EC2, ECR)
-GitHub Actions (CI/CD)

### System Architecture
1.Medical PDF documents are loaded and split into semantic chunks.
2.Each chunk is converted into vector embeddings using a Hugging Face embedding model.
3.Embeddings are stored in Pinecone Vector Database.
4.User queries are embedded at runtime.
5.Pinecone retrieves the top-k most relevant chunks.
6.Retrieved context is injected into a structured prompt.
7.A local Hugging Face LLM generates a grounded medical response.
8.Flask serves the chatbot through a web interface.

## Live Demo
The application is deployed on AWS EC2 and is publicly accessible:
🔗 **http://3.90.27.55:8080**
> Note: The application may be temporarily unavailable if the EC2 instance is stopped.

## ARCHITECTURE DIAGRAM 

User Query
   ↓
Flask Web Application
   ↓
Embedding Model
   ↓
Pinecone Vector Database
   ↓
Top-K Relevant Chunks
   ↓
Prompt + Context Injection
   ↓
Local Hugging Face LLM
   ↓
Final Medical Answer

## **Key Features**

- Retrieval-Augmented Generation (RAG) architecture
- Local LLM inference (no external API dependency)
- Vector-based semantic search using Pinecone
- Source-grounded medical responses
- Dockerized application
- Automated CI/CD using GitHub Actions
- Secure secret management using environment variables







