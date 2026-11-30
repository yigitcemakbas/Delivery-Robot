using UnityEngine;

/// <summary>
/// Moves the obstacle back and forth along its local X-axis at a constant speed
/// using Mathf.PingPong.
///
/// Unity setup (e.g. on MovingObstacle_1):
///   - Tag: MovingObstacle
///   - Collider (non-trigger)
///   - Rigidbody with Is Kinematic ON (recommended, so the agent's collisions are
///     detected reliably). Without a Rigidbody the transform is moved directly.
///
/// Position is in the parent's local space, so the whole training area can be
/// duplicated for parallel training.
/// </summary>
public class MovingObstacle : MonoBehaviour
{
    [Tooltip("How far (in units) the obstacle moves to each side of its start position.")]
    [SerializeField] private float distance = 3f;

    [Tooltip("Movement speed in units per second.")]
    [SerializeField] private float speed = 2f;

    [Tooltip("Start at a random point of the path so duplicated arenas aren't in sync.")]
    [SerializeField] private bool randomStartPhase = true;

    private Rigidbody rb;
    private Vector3 startLocalPos;
    private float phaseOffset;

    private void Awake()
    {
        rb = GetComponent<Rigidbody>();
        if (rb != null)
        {
            rb.isKinematic = true;
            rb.interpolation = RigidbodyInterpolation.Interpolate;
        }

        startLocalPos = transform.localPosition;
        phaseOffset = randomStartPhase ? Random.Range(0f, 2f * distance) : distance;
    }

    private void FixedUpdate()
    {
        if (distance <= 0f) return;

        // PingPong goes 0 -> 2*distance -> 0; shift so it's centred on the start position.
        float offset = Mathf.PingPong(Time.fixedTime * speed + phaseOffset, 2f * distance) - distance;
        Vector3 localPos = startLocalPos + Vector3.right * offset;

        Vector3 worldPos = transform.parent != null
            ? transform.parent.TransformPoint(localPos)
            : localPos;

        if (rb != null)
            rb.MovePosition(worldPos);
        else
            transform.position = worldPos;
    }

    private void OnDrawGizmosSelected()
    {
        // Show the movement path in the Scene view.
        Vector3 center = Application.isPlaying ? startLocalPos : transform.localPosition;
        Vector3 a = center - Vector3.right * distance;
        Vector3 b = center + Vector3.right * distance;
        if (transform.parent != null)
        {
            a = transform.parent.TransformPoint(a);
            b = transform.parent.TransformPoint(b);
        }
        Gizmos.color = Color.yellow;
        Gizmos.DrawLine(a, b);
        Gizmos.DrawWireSphere(a, 0.2f);
        Gizmos.DrawWireSphere(b, 0.2f);
    }
}
