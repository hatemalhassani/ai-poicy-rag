import Chat from '../components/Chat';
import AdminPanel from '../components/AdminPanel';

export default function Page() {
  return (
    <>
      <header className="page-header">
        <div className="page-logo">AI</div>
        <div>
          <p className="page-title">AI Policy &amp; Product Helper</p>
          <p className="page-subtitle">Answers grounded in your documents.</p>
        </div>
      </header>
      <main className="page-body">
        <AdminPanel />
        <Chat />
        <div className="card tips-card">
          <h3>Quick start</h3>
          <ol>
            <li>Click <strong>Ingest sample docs</strong> to index the knowledge base.</li>
            <li>Ask: <em>Can a customer return a damaged blender after 20 days?</em></li>
            <li>Ask: <em>What shipping SLA applies to East Malaysia for bulky items?</em></li>
          </ol>
        </div>
      </main>
    </>
  );
}
