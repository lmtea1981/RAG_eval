import argparse
import json
import time
from typing import List, Dict

from modules.document_loader import DocumentLoader
from modules.content_analyzer import ContentAnalyzer

# 尝试导入RagasEvaluator，如果失败则跳过RAGAS评估
try:
    from modules.ragas_evaluator import RagasEvaluator
    RAGAS_AVAILABLE = True
except ImportError as e:
    print(f"RAGAS评估模块导入失败: {e}")
    print("将跳过RAGAS评估，只运行内容分析")
    RAGAS_AVAILABLE = False

from modules.visualizer import Visualizer
from modules.result_formatter import ResultFormatter
from config import *

class RagEvaluatorMain:
    def __init__(self):
        # 初始化各个模块
        self.document_loader = DocumentLoader(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        self.content_analyzer = ContentAnalyzer(embedding_model=EMBEDDING_MODEL, similarity_threshold=SIMILARITY_THRESHOLD)
        
        # 只有当RAGAS可用时才初始化
        if RAGAS_AVAILABLE:
            self.ragas_evaluator = RagasEvaluator(llm_model=LLM_MODEL, embedding_model=EMBEDDING_MODEL)
        else:
            self.ragas_evaluator = None
        
        self.visualizer = Visualizer(style=PLOT_STYLE, colors=PLOT_COLORS, dpi=PLOT_DPI)
        self.result_formatter = ResultFormatter(verbose=VERBOSE)
    
    def parse_args(self):
        """解析命令行参数"""
        parser = argparse.ArgumentParser(description="LLM生成内容RAG评估系统")
        
        # 直接输入参数
        parser.add_argument("--generated", "-g", type=str, help="LLM生成的内容文本")
        parser.add_argument("--sources", "-s", type=str, nargs="*", help="RAG源材料列表（文件路径或URL），如果不指定则使用sources目录下的所有文件")
        
        # 文件输入
        parser.add_argument("--input-file", "-i", type=str, help="输入JSON文件路径")
        
        # 输出选项
        parser.add_argument("--output-file", "-o", type=str, help="输出结果文件路径")
        parser.add_argument("--output-plot", "-p", type=str, help="输出图形文件路径")
        parser.add_argument("--plot-type", "-t", type=str, choices=["bar", "radar", "pie"], default="bar", help="图形类型（默认bar）")
        
        # 其他选项
        parser.add_argument("--verbose", "-v", action="store_true", help="详细输出模式")
        
        return parser.parse_args()
    
    def load_input_from_file(self, input_file: str) -> Dict:
        """从文件加载输入"""
        with open(input_file, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def run_evaluation(self, generated_content: str, sources: List[str]) -> Dict:
        """运行完整的评估流程"""
        start_time = time.time()
        
        # 1. 加载源文档
        print("正在加载源文档...")
        source_documents = self.document_loader.load_multiple_documents(sources)
        if not source_documents:
            raise ValueError("没有成功加载任何源文档")
        print(f"成功加载 {len(source_documents)} 个文档块")
        
        # 2. 内容分析
        print("正在分析生成内容...")
        content_analysis = self.content_analyzer.analyze_content(generated_content, source_documents)
        
        # 3. RAGAS评估（仅当可用时）
        ragas_evaluation = None
        if RAGAS_AVAILABLE and self.ragas_evaluator:
            print("正在运行RAGAS评估...")
            try:
                ragas_evaluation = self.ragas_evaluator.evaluate_content(generated_content, source_documents)
            except Exception as e:
                print(f"RAGAS评估失败: {e}")
                ragas_evaluation = {
                    "faithfulness": 0.0,
                    "answer_relevancy": 0.0,
                    "context_recall": 0.0,
                    "context_precision": 0.0,
                    "error": str(e)
                }
        else:
            print("跳过RAGAS评估")
            ragas_evaluation = {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_recall": 0.0,
                "context_precision": 0.0,
                "error": "RAGAS评估不可用"
            }
        
        # 4. 生成可视化图形
        plot_path = None
        # 检查ragas_evaluation是否包含有效的评估指标
        has_valid_metrics = all(isinstance(v, (int, float)) for v in ragas_evaluation.values() if v != "error")
        
        if PLOT_STYLE and ragas_evaluation and has_valid_metrics:
            print("正在生成评估图形...")
            if hasattr(self, "output_plot") and self.output_plot:
                plot_path = self.output_plot
            else:
                plot_path = f"evaluation_plot_{int(time.time())}.png"
            
            self.visualizer.plot_evaluation_results(
                ragas_evaluation,
                content_analysis["hallucination_count"],
                content_analysis["total_sentences"],
                plot_type=self.plot_type if hasattr(self, "plot_type") else "bar",
                output_path=plot_path
            )
            print(f"图形已保存到: {plot_path}")
        else:
            print("跳过图形生成，因为RAGAS评估结果无效")
        
        # 5. 收集结果
        results = {
            "generated_content": generated_content,
            "sources": sources,
            "ragas_evaluation": ragas_evaluation,
            "content_analysis": content_analysis,
            "source_attributions": content_analysis["source_attributions"],
            "processing_time": time.time() - start_time
        }
        
        if plot_path:
            results["plot_path"] = plot_path
        
        return results
    
    def main(self):
        """主函数"""
        import os
        import glob
        
        try:
            # 解析命令行参数
            args = self.parse_args()
            
            # 保存参数到实例属性
            self.verbose = args.verbose
            self.plot_type = args.plot_type
            self.output_plot = args.output_plot
            
            # 加载输入
            generated_content = None
            sources = None
            
            if args.input_file:
                # 从文件加载输入
                input_data = self.load_input_from_file(args.input_file)
                generated_content = input_data.get("generated_content")
                sources = input_data.get("rag_sources", [])
            else:
                # 从命令行参数加载输入
                generated_content = args.generated
                sources = args.sources
            
            # 如果没有提供sources，则从sources目录加载所有文件
            if not sources:
                sources_dir = "sources"
                if not os.path.exists(sources_dir):
                    os.makedirs(sources_dir)
                    print(f"创建了sources目录，请将RAG源材料放入该目录")
                    return
                
                # 加载sources目录下的所有文件
                sources = glob.glob(os.path.join(sources_dir, "*"))
                if not sources:
                    print(f"sources目录下没有文件，请将RAG源材料放入该目录")
                    return
                print(f"从sources目录加载了 {len(sources)} 个文件")
            
            # 验证输入
            if not generated_content:
                raise ValueError("必须提供LLM生成的内容，可以使用--generated或--input-file参数")
            
            # 运行评估
            results = self.run_evaluation(generated_content, sources)
            
            # 输出结果
            if args.output_file:
                # 写入到输出文件
                self.result_formatter.write_to_file(results, args.output_file, format_type="json")
                print(f"结果已保存到: {args.output_file}")
            
            # 打印结果到控制台
            if self.verbose:
                print(self.result_formatter.format_detailed(results))
            else:
                print(self.result_formatter.format_brief(results))
            
        except Exception as e:
            print(f"评估失败: {e}")
            import traceback
            traceback.print_exc()
            exit(1)

if __name__ == "__main__":
    rag_evaluator = RagEvaluatorMain()
    rag_evaluator.main()