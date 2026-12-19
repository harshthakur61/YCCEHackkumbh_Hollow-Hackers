import { useState } from 'react';
import { BrowserRouter, Route, Routes, useNavigate } from 'react-router-dom';
import {
  Captions,
  Database,
  Hand,
  HelpCircle,
  ShieldCheck,
  Stethoscope,
  User,
  Video,
} from 'lucide-react';
import {
  AppShell,
  Badge,
  Button,
  Card,
  InputField,
  Modal,
} from './components/ui';
import { Doctor } from './pages/Doctor';
import { Patient } from './pages/Patient';
import { Record } from './pages/Record';

function LandingPage() {
  const navigate = useNavigate();
  const [roomId, setRoomId] = useState('room-01');
  const [roomError, setRoomError] = useState<string | undefined>(undefined);
  const [certModalOpen, setCertModalOpen] = useState(false);

  const joinAs = (role: 'patient' | 'doctor') => {
    const cleanRoom = roomId.trim();
    if (!cleanRoom) {
      setRoomError('Please enter a consultation room name before joining.');
      return;
    }
    setRoomError(undefined);
    navigate(`/${role}?room=${encodeURIComponent(cleanRoom)}`);
  };

  return (
    <AppShell
      role="Room Setup"
      connectionTone="neutral"
      connectionLabel="Ready to join"
      headerActions={
        <Button
          variant="ghost"
          icon={<HelpCircle size={18} />}
          onClick={() => setCertModalOpen(true)}
        >
          Connection Help
        </Button>
      }
    >
      <div className="ui-landing-hero">
        {/* Left Column: Brand & Value Proposition */}
        <section className="ui-landing-hero__pitch" aria-label="System overview">
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
            <Badge tone="info" icon={<ShieldCheck size={14} />}>
              Real-Time ISL Telehealth Bridge
            </Badge>
            <Badge tone="success">Sub-Second Clinical Sync</Badge>
          </div>

          <h1 className="ui-landing-hero__title">
            Private sign language consultations without barriers.
          </h1>

          <p className="ui-landing-hero__lead">
            Connect Deaf ISL patients and English-speaking clinicians in one direct,
            peer-to-peer consultation room with instant clinical translation and
            high-contrast live captions.
          </p>

          <div className="ui-landing-capabilities">
            <div className="ui-capability-tile">
              <span className="ui-capability-tile__icon" aria-hidden="true">
                <Video size={18} />
              </span>
              <span className="ui-capability-tile__title">Direct P2P Video</span>
              <span className="ui-capability-tile__desc">
                Encrypted WebRTC audio &amp; video travels directly between both laptops.
              </span>
            </div>

            <div className="ui-capability-tile">
              <span className="ui-capability-tile__icon" aria-hidden="true">
                <Hand size={18} />
              </span>
              <span className="ui-capability-tile__title">Live Sign Translation</span>
              <span className="ui-capability-tile__desc">
                Continuous ISL gesture recognition reconstructs clear clinical English.
              </span>
            </div>

            <div className="ui-capability-tile">
              <span className="ui-capability-tile__icon" aria-hidden="true">
                <Captions size={18} />
              </span>
              <span className="ui-capability-tile__title">en-IN Live Captions</span>
              <span className="ui-capability-tile__desc">
                Doctor speech streams as WCAG AAA captions with ISL sign playback.
              </span>
            </div>
          </div>
        </section>

        {/* Right Column: Room Entry Command Card */}
        <Card
          spotlight
          padding="lg"
          title="Start a Telehealth Consultation"
          subtitle="Enter a shared room name, then choose whether you are joining as the patient or the doctor."
        >
          <form
            onSubmit={(e) => {
              e.preventDefault();
              joinAs('patient');
            }}
            style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}
          >
            <InputField
              label="Consultation Room Name"
              value={roomId}
              onChange={(e) => {
                setRoomId(e.target.value);
                if (roomError) setRoomError(undefined);
              }}
              placeholder="room-01"
              hint="Both the patient and the doctor must enter the exact same room name."
              error={roomError}
              className="break-ui mono-value"
            />

            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: 'var(--space-3)',
              }}
            >
              <Button
                type="button"
                variant="primary"
                size="lg"
                icon={<User size={20} />}
                onClick={() => joinAs('patient')}
                style={{ justifyContent: 'flex-start', padding: 'var(--space-3) var(--space-4)' }}
              >
                <span style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', textAlign: 'left' }}>
                  <span>Join as Patient</span>
                  <span style={{ fontSize: 'var(--text-xs)', fontWeight: 500, opacity: 0.9 }}>
                    Sign to doctor &amp; read high-contrast live captions
                  </span>
                </span>
              </Button>

              <Button
                type="button"
                variant="secondary"
                size="lg"
                icon={<Stethoscope size={20} />}
                onClick={() => joinAs('doctor')}
                style={{ justifyContent: 'flex-start', padding: 'var(--space-3) var(--space-4)' }}
              >
                <span style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', textAlign: 'left' }}>
                  <span>Join as Doctor</span>
                  <span style={{ fontSize: 'var(--text-xs)', fontWeight: 500, color: 'var(--ink-tertiary)' }}>
                    Read clinical phrases, confirm accuracy &amp; speak back
                  </span>
                </span>
              </Button>
            </div>
          </form>

          <div
            style={{
              paddingTop: 'var(--space-4)',
              borderTop: '1px solid var(--border-subtle)',
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 'var(--space-2)',
            }}
          >
            <Button
              type="button"
              variant="ghost"
              icon={<Database size={18} />}
              onClick={() => navigate('/record')}
            >
              Open Sign &amp; Expression Recorder
            </Button>

            <Button
              type="button"
              variant="ghost"
              icon={<HelpCircle size={18} />}
              onClick={() => setCertModalOpen(true)}
            >
              Second-Laptop Setup
            </Button>
          </div>
        </Card>
      </div>

      <Modal
        open={certModalOpen}
        onClose={() => setCertModalOpen(false)}
        title="Connecting on Two Devices & HTTPS Certificate Help"
      >
        <p style={{ lineHeight: 'var(--leading-normal)' }}>
          Camera and microphone access requires a secure HTTPS connection. If you are
          opening this app from a second laptop or tablet on the same Wi-Fi network:
        </p>
        <ol
          style={{
            paddingLeft: 'var(--space-6)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-2)',
            color: 'var(--ink-primary)',
          }}
        >
          <li>
            Open <span className="mono-value">https://&lt;host-local-ip&gt;:5173</span> in
            Google Chrome.
          </li>
          <li>
            If your browser shows a local development certificate warning, choose{' '}
            <strong>Advanced</strong> and then <strong>Proceed</strong>.
          </li>
          <li>
            Allow camera and microphone permissions when prompted in the address bar.
          </li>
          <li>
            Enter the same Room Name on both devices and join with opposite roles.
          </li>
        </ol>
        <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
          <Button variant="primary" onClick={() => setCertModalOpen(false)}>
            Got it
          </Button>
        </div>
      </Modal>
    </AppShell>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/patient" element={<Patient />} />
        <Route path="/doctor" element={<Doctor />} />
        <Route path="/record" element={<Record />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
