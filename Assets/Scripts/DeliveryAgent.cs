using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
using UnityEngine.InputSystem;
#endif

/// <summary>
/// Delivery robot agent: drives around the arena, avoids walls / static / moving
/// obstacles and tries to reach the randomly placed Goal.
///
/// Unity setup (on the agent GameObject):
///   - Rigidbody (Use Gravity on; constraints are set from code)
///   - Collider (Box / Capsule)
///   - Behavior Parameters:
///       Behavior Name       = DeliveryBot   (must match config/delivery_bot.yaml)
///       Vector Obs Space    = 5
///       Actions             = Discrete, 2 branches, sizes [3, 3]
///   - Decision Requester   (Decision Period 5, Take Actions Between Decisions on)
///   - RayPerceptionSensor3D (detectable tags: Wall, Obstacle, MovingObstacle, Goal)
///   - This script, with "Target" set to the Goal object and Max Step ~1000.
///
/// Tags used: Wall, Obstacle, MovingObstacle, Goal.
/// The Goal's collider should be a trigger.
///
/// Actions:
///   Branch 0 (move): 0 = none, 1 = forward, 2 = backward
///   Branch 1 (turn): 0 = none, 1 = left,    2 = right
/// </summary>
public class DeliveryAgent : Agent
{
    [Header("References")]
    [Tooltip("The Goal / delivery zone object (tag: Goal).")]
    [SerializeField] private Transform target;

    [Tooltip("Root of this training area. Spawn positions are relative to it. " +
             "If empty, the agent's parent is used.")]
    [SerializeField] private Transform arenaRoot;

    [Header("Movement")]
    [SerializeField] private float moveSpeed = 3f;
    [SerializeField] private float turnSpeed = 180f; // degrees per second

    [Header("Spawning")]
    [Tooltip("Half the size of the square area (local X/Z) in which agent and goal can spawn. " +
             "Keep it smaller than the inner wall distance.")]
    [SerializeField] private float spawnHalfExtent = 4f;
    [SerializeField] private float agentSpawnHeight = 0.5f;
    [SerializeField] private float targetSpawnHeight = 0.5f;
    [Tooltip("Radius used to check that a spawn point is free of walls/obstacles.")]
    [SerializeField] private float spawnClearRadius = 0.8f;
    [Tooltip("Minimum distance between the agent and the goal at episode start.")]
    [SerializeField] private float minAgentTargetDistance = 3f;
    [SerializeField] private int maxSpawnAttempts = 50;

    [Header("Rewards")]
    [SerializeField] private float goalReward = 1f;
    [SerializeField] private float collisionPenalty = -1f;
    [SerializeField] private float stepPenalty = -0.001f;

    private const string WallTag = "Wall";
    private const string ObstacleTag = "Obstacle";
    private const string MovingObstacleTag = "MovingObstacle";
    private const string GoalTag = "Goal";

    private Rigidbody rb;
    private bool episodeEnding;
    // Physics step in which the current episode started. Contact callbacks that were
    // queued in the same step belong to the previous episode and are ignored.
    private float episodeStartFixedTime = -1f;

    // Max possible distance inside the spawn area, used to normalise the distance observation.
    private float MaxDistance => spawnHalfExtent * 2f * Mathf.Sqrt(2f);

    private Transform Arena => arenaRoot != null ? arenaRoot : transform.parent;

    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
        if (rb == null)
        {
            Debug.LogError("[DeliveryAgent] No Rigidbody on the agent. Adding one.");
            rb = gameObject.AddComponent<Rigidbody>();
        }
        // A kinematic Rigidbody ignores velocity, so the agent would never move.
        rb.isKinematic = false;

        // Without a DecisionRequester, Heuristic/OnActionReceived are never called.
        if (GetComponent<Unity.MLAgents.DecisionRequester>() == null)
        {
            Debug.LogWarning("[DeliveryAgent] No DecisionRequester found. Adding one (period 5).");
            var dr = gameObject.AddComponent<Unity.MLAgents.DecisionRequester>();
            dr.DecisionPeriod = 5;
            dr.TakeActionsBetweenDecisions = true;
        }

        var bp = GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
        if (bp != null && bp.BrainParameters.ActionSpec.NumDiscreteActions != 2)
        {
            Debug.LogError("[DeliveryAgent] Behavior Parameters actions must be Discrete with 2 branches " +
                           "of size 3 (Continuous Actions = 0, Discrete Branches = 2, Branch 0 Size = 3, Branch 1 Size = 3).");
        }

        // Keep the robot upright; yaw is driven by MoveRotation.
        rb.constraints = RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        rb.collisionDetectionMode = CollisionDetectionMode.Continuous;
    }

    public override void OnEpisodeBegin()
    {
        episodeEnding = false;
        episodeStartFixedTime = Time.fixedTime;

        SetLinearVelocity(Vector3.zero);
        rb.angularVelocity = Vector3.zero;

        // 1) Agent: random free position and random heading.
        Vector3 agentPos = FindFreePosition(agentSpawnHeight, null, 0f);
        Quaternion agentRot = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);
        if (Arena != null) agentRot = Arena.rotation * agentRot;

        transform.SetPositionAndRotation(agentPos, agentRot);
        rb.position = agentPos;
        rb.rotation = agentRot;

        // 2) Goal: random free position, far enough from the agent.
        if (target != null)
        {
            target.position = FindFreePosition(targetSpawnHeight, agentPos, minAgentTargetDistance);
        }
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        // Ray sensor handles walls/obstacles; these 5 floats tell the agent where the
        // goal is (even when it's out of ray range) and how it is currently moving.
        Vector3 toTarget = target != null ? target.position - transform.position : Vector3.zero;
        toTarget.y = 0f;
        Vector3 localDir = transform.InverseTransformDirection(toTarget.normalized);
        float normDistance = Mathf.Clamp01(toTarget.magnitude / MaxDistance);
        Vector3 localVel = transform.InverseTransformDirection(GetLinearVelocity()) / moveSpeed;

        sensor.AddObservation(localDir.x);   // 1  goal direction (right/left)
        sensor.AddObservation(localDir.z);   // 2  goal direction (front/back)
        sensor.AddObservation(normDistance); // 3  goal distance (0..1)
        sensor.AddObservation(localVel.x);   // 4  sideways velocity
        sensor.AddObservation(localVel.z);   // 5  forward velocity
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        if (episodeEnding || actions.DiscreteActions.Length < 2) return;

        int moveAction = actions.DiscreteActions[0];
        int turnAction = actions.DiscreteActions[1];

        float move = moveAction == 1 ? 1f : moveAction == 2 ? -1f : 0f;
        float turn = turnAction == 1 ? -1f : turnAction == 2 ? 1f : 0f;

        // Rotation around Y.
        float yaw = turn * turnSpeed * Time.fixedDeltaTime;
        rb.MoveRotation(rb.rotation * Quaternion.Euler(0f, yaw, 0f));
        rb.angularVelocity = Vector3.zero;

        // Forward / backward, keep gravity's vertical component.
        Vector3 vel = transform.forward * (move * moveSpeed);
        vel.y = GetLinearVelocity().y;
        SetLinearVelocity(vel);

        // Small per-step penalty to encourage efficient paths.
        AddReward(stepPenalty);

        // Safety net: fell out of the arena.
        if (Arena != null ? Arena.InverseTransformPoint(transform.position).y < -1f
                          : transform.position.y < -1f)
        {
            EndWithCollision();
        }
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var discrete = actionsOut.DiscreteActions;
        if (discrete.Length < 2) return; // wrong action spec, see error logged in Initialize
        discrete[0] = 0;
        discrete[1] = 0;

#if ENABLE_LEGACY_INPUT_MANAGER
        if (Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.UpArrow)) discrete[0] = 1;
        else if (Input.GetKey(KeyCode.S) || Input.GetKey(KeyCode.DownArrow)) discrete[0] = 2;

        if (Input.GetKey(KeyCode.A) || Input.GetKey(KeyCode.LeftArrow)) discrete[1] = 1;
        else if (Input.GetKey(KeyCode.D) || Input.GetKey(KeyCode.RightArrow)) discrete[1] = 2;
#elif ENABLE_INPUT_SYSTEM
        var kb = Keyboard.current;
        if (kb == null) return;

        if (kb.wKey.isPressed || kb.upArrowKey.isPressed) discrete[0] = 1;
        else if (kb.sKey.isPressed || kb.downArrowKey.isPressed) discrete[0] = 2;

        if (kb.aKey.isPressed || kb.leftArrowKey.isPressed) discrete[1] = 1;
        else if (kb.dKey.isPressed || kb.rightArrowKey.isPressed) discrete[1] = 2;
#endif
    }

    private bool IgnoreContacts => episodeEnding || Time.fixedTime == episodeStartFixedTime;

    private void OnCollisionEnter(Collision collision)
    {
        if (IgnoreContacts) return;

        if (IsBlockingTag(collision.collider.tag))
        {
            EndWithCollision();
        }
        else if (collision.collider.CompareTag(GoalTag))
        {
            EndWithGoal();
        }
    }

    private void OnTriggerEnter(Collider other)
    {
        if (IgnoreContacts) return;

        if (other.CompareTag(GoalTag))
        {
            EndWithGoal();
        }
    }

    private void EndWithGoal()
    {
        episodeEnding = true;
        AddReward(goalReward);
        Academy.Instance.StatsRecorder.Add("Delivery/SuccessRate", 1f);
        Academy.Instance.StatsRecorder.Add("Delivery/CollisionRate", 0f);
        EndEpisode();
    }

    private void EndWithCollision()
    {
        episodeEnding = true;
        AddReward(collisionPenalty);
        Academy.Instance.StatsRecorder.Add("Delivery/SuccessRate", 0f);
        Academy.Instance.StatsRecorder.Add("Delivery/CollisionRate", 1f);
        EndEpisode();
    }

    private static bool IsBlockingTag(string t)
    {
        return t == WallTag || t == ObstacleTag || t == MovingObstacleTag;
    }

    /// <summary>
    /// Picks a random point inside the spawn square that doesn't overlap walls or
    /// obstacles and, optionally, is at least minDistance away from avoidPoint.
    /// </summary>
    private Vector3 FindFreePosition(float height, Vector3? avoidPoint, float minDistance)
    {
        Vector3 candidate = ArenaToWorld(Vector3.up * height);

        for (int i = 0; i < maxSpawnAttempts; i++)
        {
            Vector3 local = new Vector3(
                Random.Range(-spawnHalfExtent, spawnHalfExtent),
                height,
                Random.Range(-spawnHalfExtent, spawnHalfExtent));
            candidate = ArenaToWorld(local);

            if (avoidPoint.HasValue)
            {
                Vector3 d = candidate - avoidPoint.Value;
                d.y = 0f;
                if (d.magnitude < minDistance) continue;
            }

            if (IsPositionFree(candidate)) return candidate;
        }

        // Fallback: last candidate (rare; increase spawn area or reduce obstacles if it happens).
        return candidate;
    }

    private bool IsPositionFree(Vector3 worldPos)
    {
        Collider[] hits = Physics.OverlapSphere(worldPos, spawnClearRadius, ~0, QueryTriggerInteraction.Ignore);
        foreach (Collider hit in hits)
        {
            if (IsBlockingTag(hit.tag)) return false;
        }
        return true;
    }

    private Vector3 ArenaToWorld(Vector3 local)
    {
        return Arena != null ? Arena.TransformPoint(local) : local;
    }

    // Rigidbody.velocity was renamed to linearVelocity in Unity 6.
    private Vector3 GetLinearVelocity()
    {
#if UNITY_2023_3_OR_NEWER
        return rb.linearVelocity;
#else
        return rb.velocity;
#endif
    }

    private void SetLinearVelocity(Vector3 v)
    {
#if UNITY_2023_3_OR_NEWER
        rb.linearVelocity = v;
#else
        rb.velocity = v;
#endif
    }
}
