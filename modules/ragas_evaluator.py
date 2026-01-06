from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from datasets import Dataset
from typing import List, Dict

# 使用langchain-ollama替代已废弃的类
try:
    from langchain_ollama import OllamaLLM as Ollama
    from langchain_ollama import OllamaEmbeddings
except ImportError:
    from langchain_community.llms import Ollama
    from langchain_community.embeddings import OllamaEmbeddings

class RagasEvaluator:
    def __init__(self, metrics=None, llm_model="qwen3:latest", embedding_model="nomic-embed-text:v1.5"):
        if metrics is None:
            self.metrics = [
                faithfulness,  # 不需要reference列
                answer_relevancy  # 不需要reference列
                # 移除context_recall和context_precision，因为它们需要reference列
            ]
        else:
            self.metrics = metrics
        
        # 配置LLM和Embedding模型，增加超时设置
        self.llm = Ollama(model=llm_model, timeout=60)
        self.embeddings = OllamaEmbeddings(model=embedding_model)
    
    def prepare_dataset(self, generated_content: str, source_documents: List) -> Dataset:
        """准备RAGAS评估所需的数据集"""
        # 提取源文档内容
        contexts = [doc.page_content for doc in source_documents]
        
        # 构建数据集
        # 注意：RAGAS需要问题、答案和上下文
        # 这里我们假设问题是从生成内容中推断的，或者使用默认问题
        dataset_dict = {
            "question": ["评估生成内容的质量"],  # 简单的默认问题
            "answer": [generated_content],
            "contexts": [contexts]
        }
        
        return Dataset.from_dict(dataset_dict)
    
    def evaluate_content(self, generated_content: str, source_documents: List) -> Dict:
        """使用RAGAS评估生成内容"""
        try:
            # 准备数据集
            dataset = self.prepare_dataset(generated_content, source_documents)
            
            # 运行评估，增加超时设置
            import os
            # 设置环境变量增加超时时间
            os.environ['REQUESTS_TIMEOUT'] = '120'
            os.environ['OLLAMA_TIMEOUT'] = '120'
            
            results = evaluate(
                dataset=dataset,
                metrics=self.metrics,
                llm=self.llm,
                embeddings=self.embeddings
            )
            
            # 添加调试信息
            print(f"evaluate返回类型: {type(results)}")
            print(f"evaluate返回结果: {results}")
            
            # 转换结果格式
            evaluation_results = {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_recall": 0.0,
                "context_precision": 0.0
            }
            
            # 处理EvaluationResult对象
            import numpy as np
            
            # 尝试多种方式获取结果
            results_dict = None
            
            # 添加详细的调试信息
            print(f"EvaluationResult类型: {type(results)}")
            print(f"EvaluationResult内容: {results}")
            print(f"EvaluationResult属性: {dir(results)}")
            
            # 1. 首先尝试从__dict__中获取内部评分字典
            if hasattr(results, '__dict__'):
                try:
                    results_internal_dict = results.__dict__
                    print(f"__dict__结果: {results_internal_dict}")
                    
                    # 检查是否有_scores_dict属性（包含所有评分的列表）
                    if '_scores_dict' in results_internal_dict:
                        scores_dict = results_internal_dict['_scores_dict']
                        print(f"_scores_dict属性: {scores_dict}")
                        results_dict = {}
                        for key, value_list in scores_dict.items():
                            # 如果是列表，取第一个值
                            if isinstance(value_list, list) and value_list:
                                results_dict[key] = value_list[0]
                            else:
                                results_dict[key] = value_list
                        print(f"从_scores_dict获取结果: {results_dict}")
                    # 检查是否有_repr_dict属性（包含平均评分）
                    elif '_repr_dict' in results_internal_dict:
                        repr_dict = results_internal_dict['_repr_dict']
                        print(f"_repr_dict属性: {repr_dict}")
                        results_dict = repr_dict
                    # 检查是否有scores属性
                    elif 'scores' in results_internal_dict:
                        scores = results_internal_dict['scores']
                        print(f"scores属性: {scores}")
                        if isinstance(scores, list) and scores:
                            results_dict = scores[0]
                    
                    if results_dict:
                        print(f"从内部属性获取结果: {results_dict}")
                except Exception as e:
                    print(f"从__dict__获取结果失败: {e}")
            
            # 2. 尝试直接访问属性（针对EvaluationResult对象）
            if results_dict is None:
                try:
                    results_dict = {}
                    # 尝试直接访问EvaluationResult的指标属性
                    for key in ['faithfulness', 'answer_relevancy', 'context_recall', 'context_precision']:
                        try:
                            # 直接访问属性
                            value = getattr(results, key)
                            results_dict[key] = value
                            print(f"直接属性访问 {key}: {value}")
                        except AttributeError:
                            pass
                    print(f"直接属性访问结果: {results_dict}")
                    if not results_dict:
                        results_dict = None
                except Exception as e:
                    print(f"直接属性访问失败: {e}")
            
            # 3. 尝试直接转换为字典
            if results_dict is None:
                try:
                    results_dict = dict(results)
                    print(f"直接转换为字典: {results_dict}")
                except Exception as e:
                    print(f"直接转换为字典失败: {e}")
            
            # 4. 尝试使用to_dict方法
            if results_dict is None and hasattr(results, 'to_dict'):
                try:
                    results_dict = results.to_dict()
                    print(f"to_dict结果: {results_dict}")
                except Exception as e:
                    print(f"to_dict失败: {e}")
            
            # 5. 尝试直接使用字典访问方式（如果支持）
            if results_dict is None:
                try:
                    results_dict = {}
                    # 尝试访问已知的指标
                    for key in ['faithfulness', 'answer_relevancy', 'context_recall', 'context_precision']:
                        if key in results:
                            results_dict[key] = results[key]
                    print(f"字典访问结果: {results_dict}")
                except Exception as e:
                    print(f"字典访问失败: {e}")
            
            # 6. 尝试使用items()方法（如果支持）
            if results_dict is None and hasattr(results, 'items'):
                try:
                    results_dict = {}
                    for key, value in results.items():
                        results_dict[key] = value
                    print(f"items()访问结果: {results_dict}")
                except Exception as e:
                    print(f"items()访问失败: {e}")
            
            # 更新评估结果
            if results_dict:
                for key, value in results_dict.items():
                    if key in evaluation_results:
                        try:
                            # 检查是否为nan
                            if isinstance(value, (int, float)):
                                if not np.isnan(value):
                                    evaluation_results[key] = float(value)
                                    print(f"更新 {key}: {value} -> {evaluation_results[key]}")
                                else:
                                    print(f"跳过 {key}: {value} (无效值)")
                            # 检查是否为numpy标量
                            elif hasattr(value, 'item'):
                                numpy_value = value.item()
                                if not np.isnan(numpy_value):
                                    evaluation_results[key] = float(numpy_value)
                                    print(f"更新 {key}: {value} (numpy) -> {evaluation_results[key]}")
                                else:
                                    print(f"跳过 {key}: {value} (numpy nan)")
                            # 检查是否为列表
                            elif isinstance(value, list):
                                if value and isinstance(value[0], (int, float)):
                                    list_value = value[0]
                                    if not np.isnan(list_value):
                                        evaluation_results[key] = float(list_value)
                                        print(f"更新 {key}: {value} (list) -> {evaluation_results[key]}")
                                    else:
                                        print(f"跳过 {key}: {value} (list with nan)")
                            else:
                                print(f"跳过 {key}: {value} (不支持的类型: {type(value)})")
                        except (ValueError, TypeError) as e:
                            print(f"转换 {key} 失败: {e}")
                            pass
            else:
                print("无法获取有效的评估结果字典")
            
            print(f"最终评估结果: {evaluation_results}")
            
            return evaluation_results
        except TimeoutError:
            print("RAGAS评估失败: 模型调用超时")
            return {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_recall": 0.0,
                "context_precision": 0.0,
                "error": "模型调用超时"
            }
        except Exception as e:
            print(f"RAGAS评估失败: {e}")
            return {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_recall": 0.0,
                "context_precision": 0.0,
                "error": str(e)
            }
    
    def evaluate_with_question(self, question: str, generated_content: str, source_documents: List) -> Dict:
        """使用指定问题进行RAGAS评估"""
        try:
            # 提取源文档内容
            contexts = [doc.page_content for doc in source_documents]
            
            # 构建数据集
            dataset_dict = {
                "question": [question],
                "answer": [generated_content],
                "contexts": [contexts]
            }
            
            dataset = Dataset.from_dict(dataset_dict)
            
            # 运行评估
            results = evaluate(
                dataset=dataset,
                metrics=self.metrics,
                llm=self.llm,
                embeddings=self.embeddings
            )
            
            # 转换结果格式
            evaluation_results = {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_recall": 0.0,
                "context_precision": 0.0
            }
            
            # 处理EvaluationResult对象
            if hasattr(results, 'to_dict'):
                # 如果有to_dict方法，使用它转换为字典
                results_dict = results.to_dict()
                for key, value in results_dict.items():
                    if key in evaluation_results:
                        try:
                            evaluation_results[key] = float(value)
                        except (ValueError, TypeError):
                            pass
            elif hasattr(results, 'items'):
                # 如果是字典类型，直接遍历
                for key, value in results.items():
                    if key in evaluation_results:
                        try:
                            if isinstance(value, list):
                                evaluation_results[key] = float(value[0]) if value else 0.0
                            else:
                                evaluation_results[key] = float(value)
                        except (ValueError, TypeError):
                            pass
            else:
                # 否则，尝试直接访问属性
                for key in evaluation_results.keys():
                    if hasattr(results, key):
                        try:
                            value = getattr(results, key)
                            evaluation_results[key] = float(value)
                        except (ValueError, TypeError):
                            pass
            
            return evaluation_results
        except TimeoutError:
            print("RAGAS评估失败: 模型调用超时")
            return {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_recall": 0.0,
                "context_precision": 0.0,
                "error": "模型调用超时"
            }
        except Exception as e:
            print(f"RAGAS评估失败: {e}")
            return {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_recall": 0.0,
                "context_precision": 0.0,
                "error": str(e)
            }