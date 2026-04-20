import { useState } from "react";
import axios from "axios";

function App() {
  const [question, setQuestion] = useState("");
  const [chat, setChat] = useState([]);

  const handleSend = async () => {
    if (!question.trim()) return;

    const userMessage = { type: "user", text: question };
    setChat((prev) => [...prev, userMessage]);
    setQuestion(""); // Clear input

    try {
      const res = await axios.post("http://localhost:4000/ask", {
        question: question,
      });
      const botMessage = { type: "bot", text: res.data.answer };
      setChat((prev) => [...prev, botMessage]);
    } catch (err) {
      setChat((prev) => [
        ...prev,
        { type: "bot", text: "❌ Lỗi khi gọi server." },
      ]);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault(); // Ngăn không xuống dòng
      handleSend();
    }
  };

  return (
    <div className="max-w-xl mx-auto p-4">
      <h1 className="text-2xl font-bold mb-4 text-center text-blue-700">
        🎓 Chatbot Tuyển sinh SIU
      </h1>
      <div className="bg-white border rounded-lg p-4 h-[500px] overflow-y-auto space-y-2 shadow">
        {chat.map((msg, i) => (
          <div
            key={i}
            className={`text-sm ${
              msg.type === "user" ? "text-right" : "text-left"
            }`}
          >
            <div
              className={`inline-block px-3 py-2 rounded-lg ${
                msg.type === "user" ? "bg-blue-200" : "bg-gray-200"
              }`}
            >
              {msg.text}
            </div>
          </div>
        ))}
      </div>
      <div className="mt-4 flex">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          className="flex-1 border border-gray-300 rounded-l-lg px-3 py-2"
          placeholder="Hỏi về tuyển sinh SIU..."
        />
        <button
          onClick={handleSend}
          className="bg-blue-600 text-white px-4 rounded-r-lg hover:bg-blue-700"
        >
          Gửi
        </button>
      </div>
    </div>
  );
}

export default App;
