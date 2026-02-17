using System;
using System.Net.Http;
using System.Text;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;
using UglyToad.PdfPig;
using System.Collections.Generic;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Hosting;
using System.IO;

class Program
{
    static async Task Main()
    {
        var builder = WebApplication.CreateBuilder();
        var app = builder.Build();

        // API endpoint
        app.MapPost("/ask", async (HttpRequest request) =>
        {
            using var reader = new StreamReader(request.Body);
            string body = await reader.ReadToEndAsync();
            var json = JObject.Parse(body);

            string question = json["question"]?.ToString() ?? "";

            string answer = await RunRag(question);

            return Results.Json(new { answer });
        });

        Console.WriteLine("🚀 API جاهز على http://localhost:5000/ask");
        await app.RunAsync("http://localhost:5000");
    }

    // ---------------------- RAG Pipeline ----------------------

    static async Task<string> RunRag(string question)
    {
        string pdfPath = @"C:\Users\USER PC\OneDrive\Desktop\Nizwa_pro.pdf";
        string collectionName = "rag_pdf_collection";

        // 1) قراءة PDF
        string pdfText = ExtractTextFromPdf(pdfPath);

        // 2) تقسيم النص
        var chunks = ChunkText(pdfText, 500);

        // 3) إنشاء Collection
        await CreateCollectionRest(collectionName);

        // 4) تخزين Embeddings
        int id = 1;
        foreach (var chunk in chunks)
        {
            var embedding = await GetEmbeddingAsync(chunk);
            await InsertPointRest(collectionName, id++, embedding, chunk);
        }

        // 5) Embedding للسؤال
        var questionEmbedding = await GetEmbeddingAsync(question);

        // 6) البحث
        var results = await SearchRest(collectionName, questionEmbedding);

        string context = "";
        foreach (var r in results)
        {
            var payload = r["payload"];
            if (payload != null && payload["text"] != null)
                context += payload["text"].ToString() + "\n";
        }

        if (string.IsNullOrWhiteSpace(context))
            return "⚠ لا يوجد سياق كافٍ للإجابة من ملف PDF.";

        // 7) الإجابة
        return await AskModelAsync(context, question);
    }

    // ---------------------- PDF ----------------------

    static string ExtractTextFromPdf(string path)
    {
        StringBuilder sb = new StringBuilder();

        using (PdfDocument pdf = PdfDocument.Open(path))
        {
            foreach (var page in pdf.GetPages())
                sb.AppendLine(page.Text);
        }

        return sb.ToString();
    }

    // ---------------------- Chunking ----------------------

    static List<string> ChunkText(string text, int chunkSize)
    {
        var chunks = new List<string>();
        if (string.IsNullOrWhiteSpace(text))
            return chunks;

        for (int i = 0; i < text.Length; i += chunkSize)
        {
            int size = Math.Min(chunkSize, text.Length - i);
            chunks.Add(text.Substring(i, size));
        }
        return chunks;
    }

    // ---------------------- Embeddings ----------------------

    static async Task<float[]> GetEmbeddingAsync(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return new float[768];

        using var client = new HttpClient();
        var body = new
        {
            model = "nomic-embed-text",
            input = text
        };

        var response = await client.PostAsync(
            "http://localhost:11434/api/embeddings",
            new StringContent(Newtonsoft.Json.JsonConvert.SerializeObject(body), Encoding.UTF8, "application/json")
        );

        string json = await response.Content.ReadAsStringAsync();
        var obj = JObject.Parse(json);

        return obj["embedding"]?.ToObject<float[]>() ?? new float[768];
    }

    // ---------------------- Qdrant REST: Create Collection ----------------------

    static async Task CreateCollectionRest(string name)
    {
        using var http = new HttpClient();

        var createBody = new
        {
            vectors = new
            {
                size = 768,
                distance = "Cosine"
            }
        };

        await http.PutAsync(
            $"http://localhost:6333/collections/{name}",
            new StringContent(Newtonsoft.Json.JsonConvert.SerializeObject(createBody), Encoding.UTF8, "application/json")
        );
    }

    // ---------------------- Qdrant REST: Insert Point ----------------------

    static async Task InsertPointRest(string collection, int id, float[] embedding, string text)
    {
        using var http = new HttpClient();

        var body = new
        {
            points = new[]
            {
                new {
                    id = id,
                    vector = embedding,
                    payload = new { text = text }
                }
            }
        };

        await http.PutAsync(
            $"http://localhost:6333/collections/{collection}/points",
            new StringContent(Newtonsoft.Json.JsonConvert.SerializeObject(body), Encoding.UTF8, "application/json")
        );
    }

    // ---------------------- Qdrant REST: Search ----------------------

    static async Task<List<JObject>> SearchRest(string collection, float[] embedding)
    {
        using var http = new HttpClient();

        var body = new
        {
            vector = embedding,
            limit = 3
        };

        var response = await http.PostAsync(
            $"http://localhost:6333/collections/{collection}/points/search",
            new StringContent(Newtonsoft.Json.JsonConvert.SerializeObject(body), Encoding.UTF8, "application/json")
        );

        string json = await response.Content.ReadAsStringAsync();
        var obj = JObject.Parse(json);

        return obj["result"]?.ToObject<List<JObject>>() ?? new List<JObject>();
    }

    // ---------------------- LLM Answering ----------------------

    static async Task<string> AskModelAsync(string context, string question)
    {
        using var client = new HttpClient();

        var body = new
        {
            model = "llama3.2:3b",
            prompt = $"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        };

        var response = await client.PostAsync(
            "http://localhost:11434/api/generate",
            new StringContent(Newtonsoft.Json.JsonConvert.SerializeObject(body), Encoding.UTF8, "application/json")
        );

        string json = await response.Content.ReadAsStringAsync();
        var obj = JObject.Parse(json);

        return obj["response"]?.ToString() ?? "لم يتم استلام رد من النموذج.";
    }
}