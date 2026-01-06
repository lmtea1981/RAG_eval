import ollama
from typing import List, Dict, Tuple
import numpy as np

class ContentAnalyzer:
    def __init__(self, embedding_model="nomic-embed-text:v1.5", similarity_threshold=0.7):
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
    
    def generate_embedding(self, text: str) -> List[float]:
        """生成文本嵌入"""
        response = ollama.embeddings(model=self.embedding_model, prompt=text)
        return response["embedding"]
    
    def cosine_similarity(self, emb1: List[float], emb2: List[float]) -> float:
        """计算余弦相似度"""
        emb1 = np.array(emb1)
        emb2 = np.array(emb2)
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    
    def split_text_into_sentences(self, text: str) -> List[str]:
        """将文本分割为句子"""
        # 简单的句子分割，实际应用中可以使用更复杂的NLP库
        sentences = []
        current_sentence = ""
        for char in text:
            current_sentence += char
            if char in [".", "!", "?"]:
                sentences.append(current_sentence.strip())
                current_sentence = ""
        if current_sentence:
            sentences.append(current_sentence.strip())
        return sentences
    
    def analyze_content(self, generated_content: str, source_documents: List) -> Dict:
        """分析生成内容"""
        # 预处理源文档，创建包含嵌入的字典
        processed_docs = []
        for doc in source_documents:
            processed_doc = {
                "page_content": doc.page_content,
                "metadata": doc.metadata,
                "embedding": self.generate_embedding(doc.page_content)
            }
            processed_docs.append(processed_doc)
        
        # 分割生成内容为句子
        generated_sentences = self.split_text_into_sentences(generated_content)
        
        # 分析每个句子
        analysis_results = []
        hallucinations = []
        source_attributions = []
        
        for i, sentence in enumerate(generated_sentences):
            sentence_embedding = self.generate_embedding(sentence)
            
            # 查找最相似的源文档
            max_similarity = 0
            best_match = None
            
            for doc in processed_docs:
                similarity = self.cosine_similarity(sentence_embedding, doc["embedding"])
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_match = doc
            
            # 判断是否为幻想内容
            is_hallucination = max_similarity < self.similarity_threshold
            
            analysis_results.append({
                "sentence": sentence,
                "position": i + 1,
                "similarity": max_similarity,
                "is_hallucination": is_hallucination,
                "best_match": best_match["metadata"] if best_match else None
            })
            
            if is_hallucination:
                hallucinations.append({
                    "text": sentence,
                    "position": f"第{i+1}句",
                    "confidence": 1 - max_similarity
                })
            else:
                source_attributions.append({
                    "generated_text": sentence,
                    "sources": [{
                        "source_type": best_match["metadata"].get("source_type", "unknown"),
                        "source_path": best_match["metadata"].get("source", "unknown"),
                        "page": best_match["metadata"].get("page", 0),
                        "similarity": max_similarity
                    }]
                })
        
        # 计算整体准确度
        total_sentences = len(analysis_results)
        accurate_sentences = total_sentences - len(hallucinations)
        accuracy = accurate_sentences / total_sentences if total_sentences > 0 else 0
        
        return {
            "accuracy": accuracy,
            "total_sentences": total_sentences,
            "accurate_sentences": accurate_sentences,
            "hallucination_count": len(hallucinations),
            "hallucinations": hallucinations,
            "source_attributions": source_attributions,
            "detailed_analysis": analysis_results
        }
    
    def detect_hallucinations(self, generated_content: str, source_documents: List[Dict]) -> List[Dict]:
        """检测AI幻想内容"""
        analysis = self.analyze_content(generated_content, source_documents)
        return analysis["hallucinations"]
    
    def track_sources(self, generated_content: str, source_documents: List[Dict]) -> List[Dict]:
        """追踪生成内容的出处"""
        analysis = self.analyze_content(generated_content, source_documents)
        return analysis["source_attributions"]