import unittest
import os
import tempfile
from main import RagEvaluatorMain
from modules.document_loader import DocumentLoader
from modules.content_analyzer import ContentAnalyzer

class TestRagEvaluation(unittest.TestCase):
    def setUp(self):
        """设置测试环境"""
        self.rag_evaluator = RagEvaluatorMain()
        self.document_loader = DocumentLoader(chunk_size=500, chunk_overlap=100)
        self.content_analyzer = ContentAnalyzer()
        
        # 创建临时测试文件
        self.temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8')
        self.temp_file.write("这是一个测试文档。用于测试RAG评估系统。这是第一句话。这是第二句话。")
        self.temp_file.close()
        
        # 测试数据
        self.test_generated_content = "这是一个测试生成内容。用于测试RAG评估系统。这是第一句话。这是第三句话。"
        self.test_sources = [self.temp_file.name]
    
    def tearDown(self):
        """清理测试环境"""
        # 删除临时文件
        if os.path.exists(self.temp_file.name):
            os.unlink(self.temp_file.name)
    
    def test_document_loader(self):
        """测试文档加载功能"""
        documents = self.document_loader.load_multiple_documents(self.test_sources)
        self.assertGreater(len(documents), 0, "文档加载失败")
        self.assertIn("测试文档", documents[0].page_content, "文档内容不正确")
    
    def test_content_analysis(self):
        """测试内容分析功能"""
        documents = self.document_loader.load_multiple_documents(self.test_sources)
        analysis = self.content_analyzer.analyze_content(self.test_generated_content, documents)
        
        # 检查分析结果
        self.assertIn("accuracy", analysis, "分析结果缺少accuracy字段")
        self.assertIn("hallucination_count", analysis, "分析结果缺少hallucination_count字段")
        self.assertGreaterEqual(analysis["accuracy"], 0, "准确率不能为负数")
        self.assertLessEqual(analysis["accuracy"], 1, "准确率不能超过1")
    
    def test_rag_evaluator_init(self):
        """测试RAG评估器初始化"""
        self.assertIsNotNone(self.rag_evaluator.document_loader, "文档加载器初始化失败")
        self.assertIsNotNone(self.rag_evaluator.content_analyzer, "内容分析器初始化失败")
        self.assertIsNotNone(self.rag_evaluator.ragas_evaluator, "RAGAS评估器初始化失败")
        self.assertIsNotNone(self.rag_evaluator.visualizer, "可视化器初始化失败")
        self.assertIsNotNone(self.rag_evaluator.result_formatter, "结果格式化器初始化失败")
    
    def test_result_formatter(self):
        """测试结果格式化功能"""
        test_results = {
            "ragas_evaluation": {
                "faithfulness": 0.9,
                "answer_relevancy": 0.85,
                "context_recall": 0.95,
                "context_precision": 0.8
            },
            "content_analysis": {
                "hallucination_count": 1,
                "accuracy": 0.8
            },
            "source_attributions": [
                {
                    "generated_text": "测试文本",
                    "sources": [{
                        "source_type": "txt",
                        "source_path": "test.txt",
                        "similarity": 0.95
                    }]
                }
            ]
        }
        
        # 测试JSON格式化
        json_result = self.rag_evaluator.result_formatter.format_json(test_results)
        self.assertIn("faithfulness", json_result, "JSON格式化缺少faithfulness字段")
        
        # 测试简洁文本格式化
        brief_result = self.rag_evaluator.result_formatter.format_brief(test_results)
        self.assertIn("忠实度", brief_result, "简洁文本格式化缺少忠实度字段")
        
        # 测试详细文本格式化
        detailed_result = self.rag_evaluator.result_formatter.format_detailed(test_results)
        self.assertIn("RAGAS评估指标", detailed_result, "详细文本格式化缺少RAGAS评估指标")
    
    def test_full_evaluation(self):
        """测试完整评估流程"""
        # 这个测试可能需要较长时间，因为包含RAGAS评估
        # 所以我们只测试基本流程，不运行完整的RAGAS评估
        try:
            documents = self.document_loader.load_multiple_documents(self.test_sources)
            analysis = self.content_analyzer.analyze_content(self.test_generated_content, documents)
            self.assertIsInstance(analysis, dict, "内容分析结果应该是字典类型")
            self.assertGreaterEqual(analysis["accuracy"], 0, "准确率应该大于等于0")
        except Exception as e:
            self.fail(f"完整评估流程失败: {e}")

if __name__ == "__main__":
    unittest.main()