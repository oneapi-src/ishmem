.. _qp_pinned:

-------------------------------
QP-Pinned Extensions (IBGDA)
-------------------------------

When the InfiniBand GPU Direct Async direct-doorbell path is active, the GPU posts work requests for a
remote PE directly to one of the RC queue pairs (QPs) to that PE.  There are
``ISHMEM_IBGDA_QPS_PER_PE`` QPs per pair of PEs.  The standard routines pick a
QP round-robin, so two operations to the same PE may travel on different QPs and
complete in any order; ``ishmem_fence`` or ``ishmem_quiet`` orders them.

The QP-pinned routines take an extra ``qp_id`` argument and post on QP
``qp_id`` modulo the number of QPs per PE pair (``ISHMEM_IBGDA_QPS_PER_PE``,
rounded up to a power of two) to the given PE.  Operations posted
to the same QP of the same PE are delivered in the order they were posted, so a
payload followed by a flag on the same QP needs no fence between them
("flag after payload").  Operations on different QPs, or to different PEs, are
not ordered with respect to each other.

All QP-pinned routines are callable from the **device** only.

The direct-doorbell path is requested with ``ISHMEM_IB_ENABLE_IBGDA=1`` (and
``ISHMEM_IBGDA_DIRECT_DOORBELL``, on by default); requesting it does not make it
active.  When its conditions are not met, initialization falls back to the
CPU-assisted mode, with a warning or, in some cases, only a debug message.
``ISHMEM_IBGDA_STRICT=1`` together with an explicit
``ISHMEM_IBGDA_DIRECT_DOORBELL=1`` makes initialization fail when the NIC's
doorbell page cannot be set up, but not in every case: it still falls back, for
example, when the kernel module that maps the doorbell page for the GPU is
missing (see ``ISHMEM_IBGDA_BAR_BACKEND``).  A program that relies on fence-free
ordering should check for these messages at startup.

.. note::
   The ordering guarantee holds only while the IBGDA direct-doorbell path is
   active.  Otherwise these routines fall back to their QP-agnostic
   counterparts (noted for each routine below), ``qp_id`` has no effect, and
   operations are ordered only as the standard routines are: use
   ``ishmemx_fence_qp`` or ``ishmem_fence`` between a payload and its flag
   when the program must also run without IBGDA.

   On Broadcom (bnxt) NICs, ``ishmemx_putmem_nbi_subgroup`` does not use
   ``qp_id``: it posts on a QP chosen round-robin, so a later operation on
   ``qp_id`` is not ordered after it.  Put a fence between the sub-group put
   and the flag on these NICs, or use ``ishmemx_putmem_nbi_work_group_qp``,
   which keeps ``qp_id``.

.. note::
   A QP is not exclusive to a caller: work-items that pass the same ``qp_id``
   for the same PE share that QP, and the ordering then applies across all of
   their operations on it.

""""""""""""""""""
ISHMEMX_PUTMEM_QP
""""""""""""""""""

.. cpp:function:: void ishmemx_putmem_qp(void* dest, const void* source, size_t nelems, int pe, unsigned int qp_id)

.. cpp:function:: template<typename Group> void ishmemx_putmem_work_group_qp(void* dest, const void* source, size_t nelems, int pe, const Group& group, unsigned int qp_id)

  :param dest: Symmetric address of the destination data object.
  :param source: Local address of the data object containing the data to be copied.
  :param nelems: Number of bytes to copy.
  :param pe: PE number of the remote PE.
  :param group: The SYCL ``group`` or ``sub_group`` on which to collectively perform the operation.
  :param qp_id: Selects the QP: ``qp_id`` modulo the number of QPs per PE pair.
  :returns: None.

**Description:**
Blocking put on the selected QP, as ``ishmem_putmem`` and
``ishmemx_putmem_work_group``: returns after the data has been copied out of
**source**.
Without the IBGDA direct-doorbell path, a blocking put through the proxy.

""""""""""""""""""""""
ISHMEMX_PUTMEM_NBI_QP
""""""""""""""""""""""

.. cpp:function:: void ishmemx_putmem_nbi_qp(void* dest, const void* source, size_t nelems, int pe, unsigned int qp_id)

.. cpp:function:: template<typename Group> void ishmemx_putmem_nbi_work_group_qp(void* dest, const void* source, size_t nelems, int pe, const Group& group, unsigned int qp_id)

.. cpp:function:: void ishmemx_putmem_nbi_subgroup(void* dest, const void* source, size_t nbytes, int pe, unsigned int qp_id, bool active, const sycl::sub_group& sg, bool force_db = false)

  :param dest: Symmetric address of the destination data object.
  :param source: Local address of the data object containing the data to be copied.
  :param nelems: Number of bytes to copy (**nbytes** for the sub-group form, one transfer for the whole sub-group).
  :param pe: PE number of the remote PE.
  :param group: The SYCL ``group`` or ``sub_group`` on which to collectively perform the operation.
  :param qp_id: Selects the QP: ``qp_id`` modulo the number of QPs per PE pair.
  :param active: Sub-group form only: ``false`` skips the call.  It must have the same value in every lane of **sg**: lanes that skip do not take part in the sub-group barriers the call uses, so mixing values can hang.
  :param sg: Sub-group form only: the sub-group; all of its lanes must call.
  :param force_db: Sub-group form only, rarely needed: the call rings its work requests once it has published them, whatever ``ISHMEM_IBGDA_DB_BATCH_SIZE`` is; ``force_db`` also rings when an earlier work request on the QP is still being written, so the call cannot publish its own yet.
  :returns: None.

**Description:**
Non-blocking put on the selected QP, as ``ishmem_putmem_nbi``: returns
immediately; the transfer completes at a later ``ishmem_quiet``,
``ishmemx_quiet_pe`` or ``ishmemx_quiet_qp`` on the same QP.
**source** must not be modified until then.
In the sub-group form all lanes of **sg** call with the same arguments and
build the work requests of that one transfer together.
Without IBGDA, a QP-agnostic non-blocking put through the host proxy; with IBGDA
but without the direct-doorbell path, a work request staged for the host proxy
(issued by lane 0 in the sub-group form).

""""""""""""""""""""""""""""""
ISHMEMX_PUTMEM_SIGNAL_QP
""""""""""""""""""""""""""""""

.. cpp:function:: void ishmemx_putmem_signal_qp(void* dest, const void* source, size_t nelems, uint64_t* sig_addr, uint64_t signal, int sig_op, int pe, unsigned int qp_id)

.. cpp:function:: template<typename Group> void ishmemx_putmem_signal_work_group_qp(void* dest, const void* source, size_t nelems, uint64_t* sig_addr, uint64_t signal, int sig_op, int pe, const Group& group, unsigned int qp_id)

  :param sig_addr: Symmetric address of the signal data object on the remote PE.
  :param signal: The value used to update **sig_addr**.
  :param sig_op: ``ISHMEM_SIGNAL_SET`` or ``ISHMEM_SIGNAL_ADD``.
  :param qp_id: Selects the QP: ``qp_id`` modulo the number of QPs per PE pair.
  :returns: None.

The other parameters are as for ``ishmem_putmem_signal``.

**Description:**
As ``ishmem_putmem_signal``, with the data and the signal posted on the
selected QP.
To the own PE, or without the IBGDA direct-doorbell path,
``ishmem_putmem_signal``.

"""""""""""""""""""""""""""""""""
ISHMEMX_ATOMIC_ADD_QP / _SET_QP
"""""""""""""""""""""""""""""""""

.. cpp:function:: void ishmemx_int_atomic_add_qp(int* dest, int value, int pe, unsigned int qp_id)

.. cpp:function:: void ishmemx_long_atomic_add_qp(long* dest, long value, int pe, unsigned int qp_id)

.. cpp:function:: long ishmemx_long_atomic_fetch_add_qp(long* dest, long value, int pe, unsigned int qp_id)

.. cpp:function:: void ishmemx_long_atomic_add_nbi_qp(long* dest, long value, int pe, unsigned int qp_id)

.. cpp:function:: void ishmemx_longlong_atomic_add_nbi_qp(long long* dest, long long value, int pe, unsigned int qp_id)

.. cpp:function:: void ishmemx_int64_atomic_add_nbi_qp(int64_t* dest, int64_t value, int pe, unsigned int qp_id)

.. cpp:function:: void ishmemx_uint64_atomic_add_nbi_qp(uint64_t* dest, uint64_t value, int pe, unsigned int qp_id)

.. cpp:function:: void ishmemx_uint64_atomic_set_nbi_qp(uint64_t* dest, uint64_t value, int pe, unsigned int qp_id)

.. cpp:function:: template<typename Group> void ishmemx_uint64_atomic_set_nbi_work_group_qp(uint64_t* dest, uint64_t value, int pe, const Group& group, unsigned int qp_id)

  :param dest: Symmetric address of the destination data object.
  :param value: The value to add, or to set.
  :param pe: PE number of the remote PE.
  :param qp_id: Selects the QP: ``qp_id`` modulo the number of QPs per PE pair.
  :returns: ``ishmemx_long_atomic_fetch_add_qp`` returns the previous value of **dest**; the others return None.

**Description:**
Atomic add, fetch-add and set on the selected QP, typically the flag after a
payload posted on the same QP.
The non-``_nbi`` forms return after the operation completes; the ``_nbi`` forms
complete at a later quiet on the same QP, but may also block:

- ``ishmemx_uint64_atomic_set_nbi_qp`` is posted as an inline RDMA write and,
  despite its name, currently blocks: with the IBGDA direct-doorbell path it
  waits until every earlier work request on the QP has been posted, including
  those of other work-groups sharing the QP, and then for its own completion.
- The ``_nbi`` adds fall back to the blocking QP-agnostic add without the
  direct-doorbell path, and also with it when the QP has no inline buffer or
  completion queue the GPU can poll.

Without the IBGDA path, the operation goes through the proxy (or, when all PEs
are on one node and device atomics are enabled, is a local atomic), and
``ishmemx_uint64_atomic_set_nbi_qp`` becomes the blocking
``ishmem_uint64_atomic_set``.

""""""""""""""""""""""""""""""""
ISHMEMX_FENCE_QP / QUIET_QP
""""""""""""""""""""""""""""""""

.. cpp:function:: void ishmemx_fence_qp(int pe, unsigned int qp_id)

.. cpp:function:: template<typename Group> void ishmemx_fence_work_group_qp(int pe, const Group& group, unsigned int qp_id)

.. cpp:function:: void ishmemx_fence_subgroup_qp(int pe, const sycl::sub_group& sg, unsigned int qp_id)

.. cpp:function:: void ishmemx_quiet_qp(int pe, unsigned int qp_id)

.. cpp:function:: template<typename Group> void ishmemx_quiet_work_group_qp(int pe, const Group& group, unsigned int qp_id)

.. cpp:function:: void ishmemx_quiet_subgroup_qp(int pe, const sycl::sub_group& sg, unsigned int qp_id)

  :param pe: PE number of the remote PE.
  :param qp_id: Selects the QP: ``qp_id`` modulo the number of QPs per PE pair.
  :returns: None.

**Description:**
``ishmemx_fence_qp`` makes the NIC start the work requests already posted on
the selected QP, so that later operations on that QP are delivered after them.
``ishmemx_quiet_qp`` waits until the operations the caller posted on the
selected QP before the call are complete, for example to reuse a source buffer
or before a flag sent on a different QP.
They cover only that QP: operations on other QPs, or to other PEs, are not
waited for.
Without the IBGDA path, ``ishmemx_fence_qp`` is ``ishmem_fence`` and
``ishmemx_quiet_qp`` is ``ishmemx_quiet_pe``.
The work-group and sub-group forms must be called by every work-item of
**group** or **sg**.

""""""""""""""""""""""""""""""""""""""
ISHMEMX_WAIT_UNTIL_QP
""""""""""""""""""""""""""""""""""""""

.. cpp:function:: void ishmemx_uint64_wait_until_qp(uint64_t* ivar, int cmp, uint64_t cmp_value, int pe, unsigned int qp_id)

.. cpp:function:: template<typename Group> void ishmemx_uint64_wait_until_work_group_qp(uint64_t* ivar, int cmp, uint64_t cmp_value, int pe, const Group& group, unsigned int qp_id)

.. cpp:function:: template<typename Group> uint64_t ishmemx_signal_wait_until_work_group_qp(uint64_t* sig_addr, int cmp, uint64_t cmp_value, int pe, const Group& group, unsigned int qp_id)

**Description:**
As ``ishmem_uint64_wait_until`` and ``ishmem_signal_wait_until`` on the local
**ivar** or **sig_addr**.
**pe** and **qp_id** name the sender and QP the flag comes from, for symmetry
with the posting routines; they do not change the wait.

**Example:**
Each work-group sends its block, then a flag, on its own QP, so the flag
arrives after the block with no fence or quiet in between.  The example relies
on the direct-doorbell path being active; a program that must also run without
it needs ``ishmemx_fence_work_group_qp(peer, grp, g)`` between the two calls:

.. code-block:: c++

   q.parallel_for(sycl::nd_range<1>{groups * wg_size, wg_size}, [=](sycl::nd_item<1> it) {
       auto grp = it.get_group();
       const unsigned int g = grp.get_group_linear_id();
       ishmemx_putmem_nbi_work_group_qp(dest + g * block, src + g * block, block, peer, grp, g);
       ishmemx_uint64_atomic_set_nbi_work_group_qp(&flags[g], 1, peer, grp, g);
       ishmemx_quiet_work_group_qp(peer, grp, g);   /* before reusing src */
   });

The receiving PE waits with ``ishmem_uint64_wait_until(&flags[g], ISHMEM_CMP_EQ, 1)``
and then reads block ``g``.
