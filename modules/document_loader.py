from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import requests
from bs4 import BeautifulSoup
import os
from urllib.parse import urlparse

class DocumentLoader:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    
    def load_document(self, source):
        """加载单个文档，根据源类型选择合适的加载器"""
        if self._is_url(source):
            return self._load_url(source)
        elif self._is_file(source):
            file_ext = os.path.splitext(source)[1].lower()
            if file_ext == '.txt':
                return self._load_txt(source)
            elif file_ext == '.md':
                return self._load_md(source)
            elif file_ext == '.pdf':
                return self._load_pdf(source)
            elif file_ext in ['.docx', '.doc']:
                return self._load_docx(source)
            else:
                raise ValueError(f"不支持的文件格式: {file_ext}")
        else:
            raise ValueError(f"无效的源类型: {source}")
    
    def load_multiple_documents(self, sources):
        """加载多个文档"""
        all_documents = []
        for source in sources:
            try:
                documents = self.load_document(source)
                all_documents.extend(documents)
            except Exception as e:
                print(f"加载文档失败 {source}: {e}")
        return all_documents
    
    def _is_url(self, source):
        """判断是否为URL"""
        try:
            result = urlparse(source)
            return all([result.scheme, result.netloc])
        except ValueError:
            return False
    
    def _is_file(self, source):
        """判断是否为文件"""
        return os.path.isfile(source)
    
    def _load_txt(self, file_path):
        """加载TXT文件"""
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()
            return self.text_splitter.split_documents(documents)
        except Exception as e:
            print(f"加载TXT文件失败 {file_path}: {e}")
            raise
    
    def _load_md(self, file_path):
        """加载Markdown文件"""
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()
            return self.text_splitter.split_documents(documents)
        except Exception as e:
            print(f"加载Markdown文件失败 {file_path}: {e}")
            raise
    
    def _load_pdf(self, file_path):
        """加载PDF文件"""
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return self.text_splitter.split_documents(documents)
    
    def _load_docx(self, file_path):
        """加载Word文档"""
        loader = Docx2txtLoader(file_path)
        documents = loader.load()
        return self.text_splitter.split_documents(documents)
    
    def _load_url(self, url):
        """加载URL内容"""
        response = requests.get(url)
        response.raise_for_status()
        
        # 使用BeautifulSoup提取文本
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # 移除脚本和样式
        for script in soup(['script', 'style']):
            script.decompose()
        
        text = soup.get_text()
        
        # 清理文本
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        # 创建文档对象
        from langchain.docstore.document import Document
        document = Document(page_content=text, metadata={"source": url})
        
        return self.text_splitter.split_documents([document])
    
    def get_document_metadata(self, source):
        """获取文档元数据"""
        if self._is_url(source):
            return {
                "type": "url",
                "source": source
            }
        elif self._is_file(source):
            file_ext = os.path.splitext(source)[1].lower()
            return {
                "type": file_ext[1:],  # 移除点号
                "source": source,
                "filename": os.path.basename(source),
                "size": os.path.getsize(source)
            }
        else:
            return {
                "type": "unknown",
                "source": source
            }