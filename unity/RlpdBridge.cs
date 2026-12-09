using System;
using System.Collections;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.SceneManagement;

// Attach to a dedicated root GameObject in the RLPD copy of the Unity 6 AutoDRIVE scene.
[DefaultExecutionOrder(10000)]
public sealed class RlpdBridge : MonoBehaviour
{
    public string scenario = "Data--FullLap_Empty";
    public int port = 9876;
    [Tooltip("Of the cameras that draw into the BEV render texture, the one whose picture is used. The recorded drives show Dashcam (Logs/sim_bev.json)")]
    public string bevCamera = "Dashcam";
    public bool randomizeServo = true;
    [Tooltip("Seconds between the command and actuator response")]
    public Vector2 delaySeconds = new Vector2(0.06f, 0.12f);
    [Tooltip("Maximum normalized steering travel per second")]
    public Vector2 servoRate = new Vector2(6f, 9f);
    [Tooltip("While a client is connected and its next command has not come yet (the learner is updating), wait for the command here for up to this many milliseconds per frame, instead of drawing frames nobody uses: those frames take the GPU from the learner. The command is taken the moment it comes. 0 = draw at full rate")]
    public int idleWaitMs = 200;

    const float Period = 0.1f;
    static RlpdBridge owner;
    static readonly FieldInfo RedLamp = typeof(TrafficSignalTrigger).GetField(
        "redLight", BindingFlags.NonPublic | BindingFlags.Instance);

    [Serializable] sealed class Command
    {
        public int version = 0, id = 0, seed = -1;
        public string op = "";
        public float steer = 0f, speed = 0f;
        // reset only, optional: spawn != 0 puts the car at this place after the scene is loaded, standing still.
        // spawn_x, spawn_z: rear axle in world metres; spawn_yaw: radians, as Frame.yaw (0 = +x, anticlockwise).
        public int spawn = 0;
        public float spawn_x = 0f, spawn_z = 0f, spawn_yaw = 0f;
        public float spawn_speed_mps = 0f, cone_pos_jitter_m = 0f;
        public int cone_seed = 0;
        public bool wide_cones = false;
        public bool reverse_route = false;
    }
    [Serializable] sealed class Frame
    {
        public int version = 2, id;
        public string error, scenario, fpv, bev;
        public float x, y, yaw, measured_speed, true_speed, lidar_resolution_deg;
        public float yaw_rate;
        public float[] lidar_m;
        public bool collision, red_light;
        public int reset_dr_version = 1, jittered_cones;
        public string cone_layout;
        public NpcFrame[] npc;
        public float sim_fixed_time;
        public bool reverse_route, npc_disabled;
    }

    const string WideScene = "Assets/Scenes/Auto_Project_F1TENTH/F1TENTH_RLPD_FullLap_20261203_WideLive.unity";
    string baseScene;
    string coneLayout;
    bool reverseRoute;
    WaypointFollower[] npcVehicles;
    [Serializable] sealed class NpcFrame
    {
        public float x, y, yaw, triggered_at, first_move_at, hold_drift;
    }

    TcpListener listener;
    int jitteredCones;
    TcpClient client;
    StreamReader reader;
    StreamWriter writer;
    Task<string> nextCommand;
    bool busy, ready;
    VehicleController car;
    Camera front, overhead;
    LIDAR scanner;
    SimCollisionCounter contacts;
    RlpdConeContacts coneContacts;
    IMU imu;
    readonly RlpdSpeedController drive = new RlpdSpeedController();
    float targetSpeed;
    double nextDrive;
    TrafficSignalTrigger[] lights;
    int collisionBase;
    float originalScale, originalCapture, delay, rate;
    System.Random rng = new System.Random();

    void Awake()
    {
        if (owner != null) { Destroy(gameObject); return; }
        owner = this;
        baseScene = gameObject.scene.path;
        DontDestroyOnLoad(gameObject);
        originalScale = Time.timeScale;
        originalCapture = Time.captureDeltaTime;
    }

    void Start()
    {
        if (owner != this) return;
        DisableTimeSlider();
        Time.timeScale = 0f;
        Application.runInBackground = true;
        listener = new TcpListener(IPAddress.Loopback, port);
        listener.Start(1);
    }

    static void DisableTimeSlider()
    {
        foreach (TimeScale slider in FindObjectsByType<TimeScale>())
            slider.enabled = false;
    }

    void CloseClient()
    {
        ready = false;
        Time.timeScale = 0f;
        client?.Close();
        reader?.Dispose();
        writer?.Dispose();
        client = null;
        reader = null;
        writer = null;
        nextCommand = null;
    }

    void OnDestroy()
    {
        if (owner != this) return;
        listener?.Stop();
        CloseClient();
        Time.timeScale = originalScale;
        Time.captureDeltaTime = originalCapture;
        owner = null;
    }

    void Update()
    {
        if (owner != this || listener == null || busy) return;
        try
        {
            if (client == null)
            {
                if (!listener.Pending()) return;
                client = listener.AcceptTcpClient();
                client.NoDelay = true;
                client.SendTimeout = 3000;
                var stream = client.GetStream();
                reader = new StreamReader(stream, Encoding.UTF8, false, 4096, true);
                writer = new StreamWriter(stream, new UTF8Encoding(false), 4096, true);
                writer.NewLine = "\n";
                writer.AutoFlush = true;
                nextCommand = reader.ReadLineAsync();
            }
            // Time stands still between commands, so the frames drawn meanwhile all show the same picture.
            if (!nextCommand.IsCompleted && (idleWaitMs <= 0 || !nextCommand.Wait(idleWaitMs))) return;
            string line = nextCommand.GetAwaiter().GetResult();
            if (line == null) { CloseClient(); return; }
            Command request = JsonUtility.FromJson<Command>(line);
            if (request == null || request.version != 2)
                throw new InvalidDataException("Expected RLPD protocol version 2 (version 1 had no yaw rate)");
            busy = true;
            StartCoroutine(Run(request));
        }
        catch (Exception e)
        {
            Debug.LogWarning("RLPD client disconnected: " + e.Message);
            CloseClient();
        }
    }

    IEnumerator Run(Command request)
    {
        // Drive the iterator here so setup/render failures are also sent to Python.
        IEnumerator operation = Execute(request);
        while (true)
        {
            object wait;
            try
            {
                if (!operation.MoveNext()) break;
                wait = operation.Current;
            }
            catch (Exception e)
            {
                Time.timeScale = 0f;
                ready = false;
                try { Reply(new Frame { id = request.id, error = e.Message }); }
                catch (Exception) { CloseClient(); }
                break;
            }
            yield return wait;
        }
        busy = false;
        if (client != null) nextCommand = reader.ReadLineAsync();
    }

    IEnumerator Execute(Command request)
    {
        if (request.op == "reset")
        {
            ready = false;
            reverseRoute = request.reverse_route;
            coneLayout = request.wide_cones ? "wide" : "base";
            string scenePath = request.wide_cones ? WideScene : baseScene;
#if UNITY_EDITOR
            var reload = UnityEditor.SceneManagement.EditorSceneManager.LoadSceneAsyncInPlayMode(
                scenePath, new LoadSceneParameters(LoadSceneMode.Single));
#else
            int sceneIndex = SceneUtility.GetBuildIndexByScenePath(scenePath);
            if (sceneIndex < 0) throw new InvalidOperationException("Add the selected course to Build Profiles: " + scenePath);
            var reload = SceneManager.LoadSceneAsync(sceneIndex, LoadSceneMode.Single);
#endif
            yield return reload;
            DisableTimeSlider();
            Time.captureDeltaTime = Period;
            Time.timeScale = 1f;
            yield return null;
            Bind();
            if (reverseRoute)
            {
                foreach (var trigger in FindObjectsByType<TrafficSignalTrigger>(FindObjectsInactive.Include))
                    trigger.DisableVehicleObstacleForEpisode();
                foreach (var vehicle in npcVehicles)
                    vehicle.gameObject.SetActive(false);
            }
            drive.Reset();
            nextDrive = Time.fixedTimeAsDouble;
            SetAction(0f, 0f);
            // Apply the project's wheel contact, track and camera calibration after reload.
            for (int i = 0; i < 32; i++) yield return null;
            jitteredCones = JitterCones(request.cone_pos_jitter_m, request.cone_seed);
            if (request.spawn != 0 || reverseRoute)
            {
                // Another start than the scene's own: move the car there now that the track has its final scale,
                // then let it come to rest on its wheels at the new spot.
                if (request.spawn != 0) Place(request.spawn_x, request.spawn_z, request.spawn_yaw);
                else
                {
                    var rear = SimGroundTruth.RearAxleOf(car);
                    var forward = car.VehicleRigidBody.transform.forward;
                    Place(rear.x, rear.z, Mathf.Atan2(forward.z, forward.x) + Mathf.PI);
                }
                SetAction(0f, 0f);
                for (int i = 0; i < 20; i++) yield return null;
                if (request.spawn_speed_mps > 0)
                {
                    float speed = Mathf.Clamp(request.spawn_speed_mps, 0f, 1.1f);
                    Vector3 velocity = car.VehicleRigidBody.transform.forward * speed;
                    foreach (var body in car.GetComponentsInChildren<Rigidbody>())
                        if (!body.isKinematic) body.linearVelocity = velocity;
                    SetAction(0f, speed);
                }
            }
            Time.timeScale = 0f;
            if (request.seed >= 0) rng = new System.Random(request.seed);
            delay = Sample(delaySeconds);
            rate = Sample(servoRate);
            collisionBase = contacts.count;

        }
        else if (request.op == "step" && ready)
        {
            SetAction(request.steer, request.speed);
            double before = Time.fixedTimeAsDouble;
            Time.timeScale = 1f;
            yield return null;
            Time.timeScale = 0f;
            double elapsed = Time.fixedTimeAsDouble - before;
            if (Math.Abs(elapsed - Period) > Time.fixedDeltaTime * 1.05)
                throw new InvalidOperationException("Unexpected action duration in physics seconds: " + elapsed);
        }
        else throw new InvalidOperationException("Expected reset or a step in an active episode");

        // One more frame with time stopped: both camera textures were rendered at the end of the frame that ran the
        // physics, so they now show the final state. (WaitForEndOfFrame is not used: in an Editor that runs in the
        // background the Game view is not repainted and that wait never ends.)
        yield return null;
        Reply(Capture(request.id));
        ready = true;
    }

    float Sample(Vector2 bounds) => Mathf.Lerp(bounds.x, bounds.y, (float)rng.NextDouble());

    // The same track roots and cone groups used by RealCarCones. Each reset reloads the scene.
    int JitterCones(float radius, int seed)
    {
        if (radius <= 0f) return 0;
        var settings = RealCarConfig.Settings;
        string[] names = (settings.cones_mirror_names ?? "").Split(',').Select(s => s.Trim())
            .Where(s => s.Length > 0).ToArray();
        var random = new System.Random(seed);
        int moved = 0;
        foreach (string rootName in (settings.track_roots ?? "").Split(','))
        {
            var root = GameObject.Find(rootName.Trim());
            if (root == null) continue;
            foreach (var group in root.GetComponentsInChildren<Transform>())
            {
                if (!names.Any(n => group.name == n || group.name.StartsWith(n + " ("))) continue;
                foreach (Transform cone in group)
                {
                    if (!cone.gameObject.activeInHierarchy) continue;
                    float x = (float)(2 * random.NextDouble() - 1) * radius;
                    float z = (float)(2 * random.NextDouble() - 1) * radius;
                    cone.position += new Vector3(x, 0f, z);
                    moved++;
                }
            }
        }
        Physics.SyncTransforms();
        return moved;
    }

    // The whole car (every rigid body of it, as one piece) to where its rear axle is at (x, z) and it looks along
    // yaw, at the height it has now and standing still. Same way as RealCarConfig.RestartCars moves it.
    void Place(float x, float z, float yaw)
    {
        if (float.IsNaN(x) || float.IsNaN(z) || float.IsNaN(yaw) || float.IsInfinity(x) || float.IsInfinity(z) || float.IsInfinity(yaw))
            throw new InvalidOperationException("Spawn pose is not finite");
        Vector3 rear = SimGroundTruth.RearAxleOf(car);
        Vector3 was = Vector3.ProjectOnPlane(car.VehicleRigidBody.transform.forward, Vector3.up).normalized;
        Vector3 to = new Vector3(Mathf.Cos(yaw), 0f, Mathf.Sin(yaw));
        Quaternion turn = Quaternion.AngleAxis(Vector3.SignedAngle(was, to, Vector3.up), Vector3.up);
        Vector3 target = new Vector3(x, rear.y, z);
        Rigidbody[] bodies = car.GetComponentsInChildren<Rigidbody>();
        var poses = bodies.Select(b => new Pose(b.transform.position, b.transform.rotation)).ToArray();
        for (int i = 0; i < bodies.Length; i++)
        {
            bodies[i].linearVelocity = Vector3.zero;
            bodies[i].angularVelocity = Vector3.zero;
            bodies[i].transform.SetPositionAndRotation(target + turn * (poses[i].position - rear), turn * poses[i].rotation);
        }
        Physics.SyncTransforms();
        RealCarCamera.Hold(1.5f);
    }

    void Bind()
    {
        var candidates = FindObjectsByType<VehicleController>()
            .Where(v => v.RealCarModel && v.VehicleRigidBody != null).ToArray();
        if (candidates.Length != 1) throw new InvalidOperationException("Expected one RealCarModel ego vehicle");
        car = candidates[0];
        npcVehicles = FindObjectsByType<WaypointFollower>(FindObjectsInactive.Include);
        var rig = FindObjectsByType<Socket>(FindObjectsInactive.Include)
            .FirstOrDefault(s => s.VehicleControllers != null && Array.IndexOf(s.VehicleControllers, car) >= 0);
        if (rig == null) throw new InvalidOperationException("Socket component has no ego vehicle sensor mapping");
        int index = Array.IndexOf(rig.VehicleControllers, car);
        front = rig.FrontCameras[index];
        imu = rig.InertialMeasurementUnits[index];
        // Two cameras of the F1TENTH scene (Rearcam, Dashcam) draw into the BEV texture and the one that renders last
        // stays in it. Which one that is changes when the scene is loaded again, so only the chosen one is left on.
        var views = FindObjectsByType<Camera>()
            .Where(c => c.targetTexture != null && c.targetTexture.name == RealCarConfig.Settings.bev_texture).ToArray();
        overhead = views.FirstOrDefault(c => c.name == bevCamera);
        if (overhead == null)
            throw new InvalidOperationException("No camera '" + bevCamera + "' draws into the BEV texture (found: "
                + string.Join(", ", views.Select(c => c.name)) + ")");
        foreach (Camera other in views)
            if (other != overhead) other.enabled = false;
        scanner = car.GetComponentInChildren<LIDAR>(true);
        if (front == null || overhead == null || scanner == null || imu == null)
            throw new InvalidOperationException("Missing FPV, BEV, IMU or LiDAR on the selected vehicle");
        if (!RealCarConfig.Active)
            throw new InvalidOperationException("Enable the Unity 6 AutoDRIVE real_car.json calibration");
        // RealCarConfig gives the LiDAR its real layout only through an active Socket object, which exists after
        // "Connect". This bridge runs without Connect, and every reset loads a new LiDAR object with the layout saved
        // in the scene: apply the same real_car.json values here.
        var layout = RealCarConfig.Settings;
        scanner.ScanRate = Mathf.Clamp(layout.lidar_scan_rate_hz, 1f, 100f);
        scanner.MinimumAngularRange = layout.lidar_min_angle_deg;
        scanner.MaximumAngularRange = layout.lidar_max_angle_deg;
        scanner.Resolution = Mathf.Max(layout.lidar_resolution_deg, 0.01f);
        scanner.MinimumLinearRange = layout.lidar_min_range_m;
        scanner.MaximumLinearRange = layout.lidar_max_range_m;
        scanner.SeeInvisibleTriggers = layout.lidar_see_invisible_triggers;
        contacts = car.VehicleRigidBody.GetComponent<SimCollisionCounter>();
        if (contacts == null) contacts = car.VehicleRigidBody.gameObject.AddComponent<SimCollisionCounter>();
        coneContacts = car.VehicleRigidBody.gameObject.AddComponent<RlpdConeContacts>();
        lights = FindObjectsByType<TrafficSignalTrigger>()
            .Where(light => light.GetComponentInParent<TLController>() != null).ToArray();
        if (lights.Length > 0 && RedLamp == null)
            throw new InvalidOperationException("TrafficSignalTrigger.redLight is unavailable");
    }

    void SetAction(float steer, float speed)
    {
        if (car.RealSpeedPerDuty <= 0f || car.RealDutyLimit <= 0f || car.SteeringLimit <= 0f)
            throw new InvalidOperationException("Invalid real-car actuator calibration");
        float steerCmd = steer * Mathf.Rad2Deg / car.SteeringLimit;
        
        if (Mathf.Abs(steerCmd) > 1.0001f || speed < 0f || speed > 1.10001f)
            throw new InvalidOperationException("Requested physical action exceeds RealCarModel limits");
        car.DrivingMode = 1;
        targetSpeed = speed;
        car.AutonomousSteering = Mathf.Clamp(steerCmd, -1f, 1f);
        if (randomizeServo && ready)
        {
            // Update after RealCarConfig's render-frame writes and before the next fixed step.
            car.RealSteeringDelay = delay;
            car.RealSteeringRate = rate * car.SteeringLimit;
        }
    }

    float MeasuredSpeed()
    {
        // Socket.cs F4 serialization, unity_vesc ERPM rounding, then the legacy decoder.
        double mps = Math.Round(imu.CurrentLinearVelocity[0], 4, MidpointRounding.ToEven);
        return (float)(Math.Round(mps * 4614.0, MidpointRounding.ToEven) / 4614.0);
    }

    void FixedUpdate()
    {
        if (owner != this || car == null || Time.fixedTimeAsDouble + 1e-6 < nextDrive) return;
        nextDrive = Time.fixedTimeAsDouble + 0.02;
        float duty = drive.Step(targetSpeed, MeasuredSpeed(), Time.fixedTimeAsDouble);
        car.AutonomousThrottle = Mathf.Clamp(duty / car.RealDutyLimit, 0f, 1f);
    }

    Frame Capture(int id)
    {
        if (Math.Abs(scanner.MinimumAngularRange + 180f) > 0.01f ||
            Math.Abs(scanner.MaximumAngularRange - 180f) > 0.01f)
            throw new InvalidOperationException("Set LiDAR angular range to -180 through +180 degrees");
        scanner.LaserScan();
        var ranges = scanner.CurrentRangeArray;
        // Python maps the full Unity sweep into the physical sensor's recorded angular layout.
        var scan = new float[ranges.Length];
        for (int i = 0; i < scan.Length; i++)
        {
            if (!float.TryParse(ranges[i], NumberStyles.Float, CultureInfo.InvariantCulture, out float distance)
                || float.IsInfinity(distance) || float.IsNaN(distance)) distance = 15f;
            scan[i] = distance;
        }
        var rear = SimGroundTruth.RearAxleOf(car);
        var body = car.VehicleRigidBody;
        var fwd = body.transform.forward;
        Vector3 velocity = body.linearVelocity;
        return new Frame {
            id = id, scenario = scenario, x = rear.x, y = rear.z, yaw = Mathf.Atan2(fwd.z, fwd.x),
            true_speed = velocity.x * fwd.x + velocity.z * fwd.z, measured_speed = MeasuredSpeed(),
            // Unity turns clockwise (seen from above) for a positive rotation about +y, yaw above grows anticlockwise.
            yaw_rate = -body.angularVelocity.y,
            cone_layout = coneLayout, sim_fixed_time = (float)Time.fixedTimeAsDouble,
            reverse_route = reverseRoute, npc_disabled = reverseRoute && npcVehicles.All(n => n == null || !n.gameObject.activeInHierarchy),
            npc = npcVehicles.Where(n => n != null && n.gameObject.activeInHierarchy && n.waypoints != null && n.waypoints.Length > 0)
                .Select(n => new NpcFrame {
                    x = n.transform.position.x, y = n.transform.position.z,
                    yaw = Mathf.Atan2(n.transform.forward.z, n.transform.forward.x),
                    triggered_at = (float)n.TriggerTime, first_move_at = (float)n.FirstMoveTime,
                    hold_drift = n.HoldDrift
                }).ToArray(),
            jittered_cones = jitteredCones, collision = contacts.count > collisionBase || coneContacts.hit,
            red_light = lights.Any(l => RedLamp.GetValue(l) is GameObject lamp && lamp.activeInHierarchy),
            lidar_m = scan, lidar_resolution_deg = scanner.Resolution, fpv = CaptureJpeg(front), bev = CaptureJpeg(overhead)
        };
    }

    static string CaptureJpeg(Camera cam)
    {
        RenderTexture rt = cam.targetTexture;
        if (rt == null || !rt.IsCreated() || !cam.isActiveAndEnabled)
            throw new InvalidOperationException("Camera missing a live render texture: " + cam.name);
        var previous = RenderTexture.active;
        var image = new Texture2D(rt.width, rt.height, TextureFormat.RGB24, false);
        try
        {
            RenderTexture.active = rt;
            image.ReadPixels(new Rect(0f, 0f, rt.width, rt.height), 0, 0, false);
            image.Apply(false);
            return Convert.ToBase64String(image.EncodeToJPG(75));
        }
        finally { RenderTexture.active = previous; Destroy(image); }
    }

    void Reply(Frame frame) => writer.WriteLine(JsonUtility.ToJson(frame));
}

// AutoDRIVE maps use small trigger boxes for cone bodies, so no collision callback fires for them.
public sealed class RlpdConeContacts : MonoBehaviour
{
    public bool hit;
    void OnTriggerEnter(Collider other)
    {
        Vector3 size = other.bounds.size;
        if (Mathf.Max(size.x, size.z) > 0.30f) return;
        for (Transform part = other.transform; part != null; part = part.parent)
            if (part.name.IndexOf("cone", StringComparison.OrdinalIgnoreCase) >= 0)
            { hit = true; return; }
    }
}

// Port of clean_drivers/vesc_bridge/vesc_math.SpeedController with sim.yaml gains.
// The simulator supplies fresh velocity feedback at every 50 Hz control tick.
public sealed class RlpdSpeedController
{
    float duty, integral;
    bool launched, breakaway, failed, coast;
    double launchStart;
    int coastCount;

    public void Reset()
    {
        duty = integral = 0f;
        launched = breakaway = failed = coast = false;
        coastCount = 0;
    }

    public float Step(float target, float feedback, double now)
    {
        if (target <= 0.001f) { Reset(); return 0f; }
        if (failed) return 0f;
        float velocity = Mathf.Max(feedback, 0f);
        float error = target - velocity;
        float ff = target <= 0.08f ? 0.05f * target / 0.08f : 0.05f + 0.025f * (target - 0.08f);
        float upper = Mathf.Min(0.09f, duty + 0.004f);
        float lower = Mathf.Max(0f, duty - 0.004f);
        if (!launched && velocity < 0.08f && target >= 0.10f)
        {
            launched = breakaway = true;
            launchStart = now;
        }
        if (breakaway)
        {
            if (velocity >= 0.08f)
            {
                integral = Mathf.Clamp(Mathf.Max(integral, duty - ff - 0.03f * error), -0.02f, 0.02f);
                breakaway = false;
            }
            else if (now - launchStart >= 0.55)
            {
                failed = true;
                integral = duty = 0f;
                return duty;
            }
            else return duty = Mathf.Min(0.06f, upper);
        }
        if (error <= -0.12f) { coast = true; coastCount = 0; }
        else if (coast && (++coastCount >= 2 || error >= -0.11f)) coast = false;
        if (coast) { integral = Mathf.Min(0f, integral); return duty = 0f; }

        float trial = Mathf.Clamp(integral + 0.024f * error * 0.02f, -0.02f, 0.02f);
        float raw = ff + (error < 0f ? 0.24f : 0.03f) * error + trial;
        duty = Mathf.Clamp(raw, lower, upper);
        if (Mathf.Abs(raw - duty) < 1e-9f || (raw > duty && error < 0f) || (raw < duty && error > 0f))
            integral = trial;
        return duty;
    }
}
