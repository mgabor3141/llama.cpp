#include "../ggml/src/ggml-moe-expert-store.h"

#include <cstdio>
#include <limits>

static int failures = 0;
static uint64_t cleanup_serial = 0;
static size_t cleanup_ranges = 0;

static void expect(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        failures++;
    }
}

static void inventory_cleanup_probe(
        uint64_t model_serial,
        const ggml_moe_expert_inventory_range * ranges,
        size_t range_count,
        void *) {
    cleanup_serial = model_serial;
    cleanup_ranges = range_count;
    for (size_t index = 0; index < range_count; index++) {
        expect(ranges[index].data != nullptr && ranges[index].bytes > 0,
                "inventory cleanup must report concrete part ranges");
    }
}

static void expect_status(
        ggml_moe_expert_store_status actual,
        ggml_moe_expert_store_status expected,
        const char * message) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL: %s: got %s, expected %s\n", message,
                ggml_moe_expert_store_status_name(actual),
                ggml_moe_expert_store_status_name(expected));
        failures++;
    }
}

static ggml_moe_expert_key key(uint64_t owner, int64_t expert) {
    return {owner, expert};
}

static bool same_key(ggml_moe_expert_key lhs, ggml_moe_expert_key rhs) {
    return lhs.owner == rhs.owner && lhs.expert == rhs.expert;
}

static ggml_moe_expert_store * make_store(
        size_t slots, size_t slot_capacity, bool exclusive_metadata = false) {
    const ggml_moe_expert_store_config config = {
        slots, slot_capacity, exclusive_metadata ? 1 : 0,
    };
    ggml_moe_expert_store * store = ggml_moe_expert_store_create(&config);
    expect(store != nullptr, "store creation should succeed");
    return store;
}

static void destroy_store(ggml_moe_expert_store * store) {
    expect_status(ggml_moe_expert_store_destroy(store),
            GGML_MOE_EXPERT_STORE_OK, "drained store destruction");
}

static void register_one_part(
        ggml_moe_expert_store * store,
        ggml_moe_expert_key bundle,
        size_t bytes) {
    const ggml_moe_expert_part part = {
        GGML_MOE_EXPERT_PART_OTHER, bytes,
    };
    expect_status(ggml_moe_expert_store_register(store, bundle, &part, 1),
            GGML_MOE_EXPERT_STORE_OK, "one-part shadow bundle registration");
}

static void register_bundle(
        ggml_moe_expert_store * store,
        ggml_moe_expert_key bundle,
        size_t gate, size_t up, size_t down) {
    const ggml_moe_expert_part parts[] = {
        {GGML_MOE_EXPERT_PART_GATE, gate},
        {GGML_MOE_EXPERT_PART_UP, up},
        {GGML_MOE_EXPERT_PART_DOWN, down},
    };
    expect_status(ggml_moe_expert_store_register(store, bundle, parts, 3),
            GGML_MOE_EXPERT_STORE_OK, "atomic three-projection bundle registration");
}

static ggml_moe_expert_store_ticket upload(
        ggml_moe_expert_store * store,
        ggml_moe_expert_key bundle,
        int32_t slot) {
    ggml_moe_expert_store_ticket ticket = {};
    expect_status(ggml_moe_expert_store_begin_upload(store, bundle, slot, &ticket),
            GGML_MOE_EXPERT_STORE_OK, "begin upload");
    return ticket;
}

static void complete(
        ggml_moe_expert_store * store,
        const ggml_moe_expert_store_ticket & ticket,
        const char * message) {
    expect_status(ggml_moe_expert_store_complete(store, &ticket),
            GGML_MOE_EXPERT_STORE_OK, message);
}

static struct ggml_moe_expert_store_snapshot snapshot(ggml_moe_expert_store * store) {
    struct ggml_moe_expert_store_snapshot result = {};
    expect_status(ggml_moe_expert_store_snapshot(store, &result),
            GGML_MOE_EXPERT_STORE_OK, "snapshot");
    return result;
}

static void test_registration_and_accounting() {
    const ggml_moe_expert_store_config zero_slots = {0, 1024, 0};
    expect(ggml_moe_expert_store_create(&zero_slots) == nullptr,
            "zero-slot store must be rejected");
    const ggml_moe_expert_store_config overflowing = {
        std::numeric_limits<size_t>::max(), 2, 0,
    };
    expect(ggml_moe_expert_store_create(&overflowing) == nullptr,
            "slot allocation accounting overflow must be rejected");

    ggml_moe_expert_store * store = make_store(2, 120);
    const ggml_moe_expert_key bundle = key(11, 7);
    register_bundle(store, bundle, 40, 30, 50);

    struct ggml_moe_expert_store_snapshot state = snapshot(store);
    expect(state.bundle_count == 1, "registered bundle count");
    expect(state.logical_bytes == 120, "bundle parts must account atomically");
    expect(state.host_valid_bytes == 120 && state.device_valid_bytes == 0,
            "new bundle must have exactly one valid host copy");
    expect(state.duplicate_bytes == 0 && state.occupied_slots == 0,
            "new bundle must not consume a device slot");
    expect(state.slot_capacity_bytes == 240, "fixed slot capacity accounting");

    const ggml_moe_expert_part too_large[] = {
        {GGML_MOE_EXPERT_PART_GATE, 121},
    };
    expect_status(ggml_moe_expert_store_register(store, key(11, 8), too_large, 1),
            GGML_MOE_EXPERT_STORE_CAPACITY, "oversized bundle rejection");
    const ggml_moe_expert_part duplicate_roles[] = {
        {GGML_MOE_EXPERT_PART_UP, 40},
        {GGML_MOE_EXPERT_PART_UP, 40},
    };
    expect_status(ggml_moe_expert_store_register(store, key(11, 9), duplicate_roles, 2),
            GGML_MOE_EXPERT_STORE_INVALID_ARGUMENT, "duplicate projection role rejection");
    expect_status(ggml_moe_expert_store_register(store, bundle, too_large, 1),
            GGML_MOE_EXPERT_STORE_CAPACITY,
            "validation should fail before duplicate-key lookup");

    expect_status(ggml_moe_expert_store_unregister(store, bundle),
            GGML_MOE_EXPERT_STORE_OK, "host bundle unregister");
    expect(snapshot(store).logical_bytes == 0, "unregister must remove logical bytes");
    destroy_store(store);
}

static void test_shadow_safety_failure_and_generation() {
    ggml_moe_expert_store * store = make_store(1, 96);
    const ggml_moe_expert_key bundle = key(22, 3);
    register_bundle(store, bundle, 32, 32, 32);

    struct ggml_moe_expert_store_pin host_pin = {};
    expect_status(ggml_moe_expert_store_pin(
            store, bundle, GGML_MOE_EXPERT_TIER_HOST, &host_pin),
            GGML_MOE_EXPERT_STORE_OK, "pin authoritative host bundle");
    ggml_moe_expert_store_ticket blocked_upload = {};
    expect_status(ggml_moe_expert_store_begin_upload(
            store, bundle, 0, &blocked_upload),
            GGML_MOE_EXPERT_STORE_BUSY, "host pin must block upload transition");
    expect_status(ggml_moe_expert_store_unregister(store, bundle),
            GGML_MOE_EXPERT_STORE_BUSY, "host pin must block unregister");
    expect_status(ggml_moe_expert_store_unpin(store, &host_pin),
            GGML_MOE_EXPERT_STORE_OK, "unpin authoritative host bundle");

    ggml_moe_expert_store_selection selected = {};
    expect_status(ggml_moe_expert_store_select_slot(store, 96, &selected),
            GGML_MOE_EXPERT_STORE_OK, "select free slot");
    expect(selected.slot == 0 && !selected.occupied,
            "only fixed slot should be selected as free");

    ggml_moe_expert_store_ticket failed_upload = upload(store, bundle, selected.slot);
    struct ggml_moe_expert_store_snapshot state = snapshot(store);
    expect(state.transitional_bundles == 1 && state.host_valid_bytes == 96 &&
           state.device_valid_bytes == 0 && state.occupied_slots == 1,
            "upload must retain the proven host copy while reserving one slot");
    expect_status(ggml_moe_expert_store_fail(store, &failed_upload),
            GGML_MOE_EXPERT_STORE_OK, "failed upload rollback");
    state = snapshot(store);
    expect(state.host_valid_bytes == 96 && state.device_valid_bytes == 0 &&
           state.occupied_slots == 0 && state.transitional_bundles == 0,
            "failed upload must return to host and free its slot");
    expect(state.registrations == 1 && state.uploads_started == 1 &&
           state.uploads_rolled_back == 1 && state.uploads_completed == 0,
            "failed upload must be observable in monotonic counters");
    expect_status(ggml_moe_expert_store_complete(store, &failed_upload),
            GGML_MOE_EXPERT_STORE_STALE, "completed failed ticket must be stale");

    const ggml_moe_expert_store_ticket successful_upload = upload(store, bundle, 0);
    complete(store, successful_upload, "complete upload into shadow");
    state = snapshot(store);
    expect(state.logical_bytes == 96 && state.host_valid_bytes == 96 &&
           state.device_valid_bytes == 96 && state.duplicate_bytes == 96,
            "shadow mode must expose duplicate bytes explicitly");
    expect(state.uploads_started == 2 && state.uploads_completed == 1,
            "successful upload must be observable in monotonic counters");

    ggml_moe_expert_store_ticket release_host = {};
    expect_status(ggml_moe_expert_store_begin_host_release(store, bundle, &release_host),
            GGML_MOE_EXPERT_STORE_UNSAFE,
            "shadow-only store must reject host release before touching state");
    ggml_moe_expert_store_info info = {};
    expect_status(ggml_moe_expert_store_query(store, bundle, &info),
            GGML_MOE_EXPERT_STORE_OK, "query shadow bundle");
    expect(info.location == GGML_MOE_EXPERT_LOCATION_SHADOW,
            "unsafe host release must leave shadow state unchanged");

    struct ggml_moe_expert_store_pin pin = {};
    expect_status(ggml_moe_expert_store_pin(
            store, bundle, GGML_MOE_EXPERT_TIER_DEVICE, &pin),
            GGML_MOE_EXPERT_STORE_OK, "pin device shadow");
    ggml_moe_expert_store_ticket release_device = {};
    expect_status(ggml_moe_expert_store_begin_device_release(
            store, bundle, &release_device),
            GGML_MOE_EXPERT_STORE_BUSY, "pinned device shadow cannot be evicted");
    expect_status(ggml_moe_expert_store_unpin(store, &pin),
            GGML_MOE_EXPERT_STORE_OK, "unpin device shadow");
    expect_status(ggml_moe_expert_store_unpin(store, &pin),
            GGML_MOE_EXPERT_STORE_STALE, "double unpin must be rejected");

    expect_status(ggml_moe_expert_store_begin_device_release(
            store, bundle, &release_device),
            GGML_MOE_EXPERT_STORE_OK, "begin shadow eviction");
    complete(store, release_device, "complete shadow eviction");
    state = snapshot(store);
    expect(state.host_valid_bytes == state.logical_bytes &&
           state.device_valid_bytes == 0 && state.duplicate_bytes == 0 &&
           state.occupied_slots == 0,
            "shadow eviction must restore one-copy host accounting");
    expect(state.device_releases_started == 1 &&
           state.device_releases_completed == 1,
            "shadow eviction must be observable in monotonic counters");
    expect_status(ggml_moe_expert_store_unregister(store, bundle),
            GGML_MOE_EXPERT_STORE_OK, "unregister evicted host bundle");
    state = snapshot(store);
    expect(state.unregisters == 1 && state.bundle_count == 0,
            "unregister must be observable and remove bundle lifetime");

    destroy_store(store);
}

static void test_exclusive_metadata_transitions() {
    ggml_moe_expert_store * store = make_store(1, 90, true);
    const ggml_moe_expert_key bundle = key(33, 1);
    register_bundle(store, bundle, 30, 30, 30);

    ggml_moe_expert_store_ticket ticket = upload(store, bundle, 0);
    complete(store, ticket, "exclusive upload copy completion");

    ggml_moe_expert_store_ticket release_host = {};
    struct ggml_moe_expert_store_pin host_pin = {};
    expect_status(ggml_moe_expert_store_pin(
            store, bundle, GGML_MOE_EXPERT_TIER_HOST, &host_pin),
            GGML_MOE_EXPERT_STORE_OK, "pin host side of complete atomic bundle");
    expect_status(ggml_moe_expert_store_begin_host_release(store, bundle, &release_host),
            GGML_MOE_EXPERT_STORE_BUSY,
            "host pin must block exclusive host release");
    expect_status(ggml_moe_expert_store_unpin(store, &host_pin),
            GGML_MOE_EXPERT_STORE_OK, "unpin host side of atomic bundle");
    expect_status(ggml_moe_expert_store_begin_host_release(store, bundle, &release_host),
            GGML_MOE_EXPERT_STORE_OK, "begin acknowledged host release");
    expect(snapshot(store).duplicate_bytes == 90,
            "release preparation must retain both valid copies");
    expect_status(ggml_moe_expert_store_fail(store, &release_host),
            GGML_MOE_EXPERT_STORE_OK, "failed host release rollback");
    expect(snapshot(store).duplicate_bytes == 90,
            "failed host release must return to shadow");

    expect_status(ggml_moe_expert_store_begin_host_release(store, bundle, &release_host),
            GGML_MOE_EXPERT_STORE_OK, "retry acknowledged host release");
    complete(store, release_host, "commit acknowledged host release");
    struct ggml_moe_expert_store_snapshot state = snapshot(store);
    expect(state.logical_bytes == 90 && state.host_valid_bytes == 0 &&
           state.device_valid_bytes == 90 && state.duplicate_bytes == 0 &&
           state.occupied_slots == 1,
            "device state must have exactly one valid accounted copy");

    struct ggml_moe_expert_store_pin pin = {};
    expect_status(ggml_moe_expert_store_pin(
            store, bundle, GGML_MOE_EXPERT_TIER_DEVICE, &pin),
            GGML_MOE_EXPERT_STORE_OK, "pin exclusive device bundle");
    ggml_moe_expert_store_ticket download = {};
    expect_status(ggml_moe_expert_store_begin_download(store, bundle, &download),
            GGML_MOE_EXPERT_STORE_BUSY, "pin must block exclusive download transition");
    expect_status(ggml_moe_expert_store_unpin(store, &pin),
            GGML_MOE_EXPERT_STORE_OK, "unpin exclusive device bundle");

    expect_status(ggml_moe_expert_store_begin_download(store, bundle, &download),
            GGML_MOE_EXPERT_STORE_OK, "begin device-to-host download");
    expect_status(ggml_moe_expert_store_fail(store, &download),
            GGML_MOE_EXPERT_STORE_OK, "failed download rollback");
    state = snapshot(store);
    expect(state.host_valid_bytes == 0 && state.device_valid_bytes == 90,
            "failed download must retain the proven device copy");
    expect_status(ggml_moe_expert_store_complete(store, &download),
            GGML_MOE_EXPERT_STORE_STALE, "failed download ticket must become stale");

    expect_status(ggml_moe_expert_store_begin_download(store, bundle, &download),
            GGML_MOE_EXPERT_STORE_OK, "retry device-to-host download");
    complete(store, download, "complete device-to-host download");
    expect(snapshot(store).duplicate_bytes == 90,
            "completed download must enter explicit shadow state");

    ggml_moe_expert_store_ticket release_device = {};
    expect_status(ggml_moe_expert_store_begin_device_release(
            store, bundle, &release_device),
            GGML_MOE_EXPERT_STORE_OK, "begin device release");
    expect_status(ggml_moe_expert_store_fail(store, &release_device),
            GGML_MOE_EXPERT_STORE_OK, "failed device release rollback");
    expect(snapshot(store).duplicate_bytes == 90,
            "failed device release must retain shadow copies");
    expect_status(ggml_moe_expert_store_begin_device_release(
            store, bundle, &release_device),
            GGML_MOE_EXPERT_STORE_OK, "retry device release");
    complete(store, release_device, "commit device release");
    state = snapshot(store);
    expect(state.host_valid_bytes == 90 && state.device_valid_bytes == 0 &&
           state.duplicate_bytes == 0 && state.occupied_slots == 0,
            "host state must have exactly one valid accounted copy");

    destroy_store(store);
}

static void test_transition_aba_and_atomic_release_gate() {
    {
        ggml_moe_expert_store * store = make_store(1, 48);
        const ggml_moe_expert_key bundle = key(50, 2);
        register_one_part(store, bundle, 48);

        ggml_moe_expert_store_ticket old_ticket = upload(store, bundle, 0);
        expect_status(ggml_moe_expert_store_fail(store, &old_ticket),
                GGML_MOE_EXPERT_STORE_OK, "rollback first incarnation upload");
        expect_status(ggml_moe_expert_store_unregister(store, bundle),
                GGML_MOE_EXPERT_STORE_OK, "unregister first bundle incarnation");
        register_one_part(store, bundle, 48);
        ggml_moe_expert_store_ticket new_ticket = upload(store, bundle, 0);

        expect(old_ticket.generation == new_ticket.generation &&
               old_ticket.slot == new_ticket.slot,
                "ABA regression must recreate the old per-bundle generation and slot");
        expect(old_ticket.serial != new_ticket.serial,
                "store-wide transition serial must not be reused across incarnations");
        expect_status(ggml_moe_expert_store_complete(store, &old_ticket),
                GGML_MOE_EXPERT_STORE_STALE,
                "old incarnation ticket must not complete the new upload");
        complete(store, new_ticket, "complete new incarnation upload");
        destroy_store(store);
    }

    {
        ggml_moe_expert_store * store = make_store(1, 48, true);
        const ggml_moe_expert_key bundle = key(51, 4);
        register_one_part(store, bundle, 48);
        ggml_moe_expert_store_ticket ticket = upload(store, bundle, 0);
        complete(store, ticket, "complete one-part shadow upload");

        ggml_moe_expert_store_info info = {};
        expect_status(ggml_moe_expert_store_query(store, bundle, &info),
                GGML_MOE_EXPERT_STORE_OK, "query one-part bundle eligibility");
        expect(!info.exclusive_eligible,
                "one-part OTHER bundle must not be exclusive-release eligible");
        ggml_moe_expert_store_ticket host_release = {};
        expect_status(ggml_moe_expert_store_begin_host_release(
                store, bundle, &host_release),
                GGML_MOE_EXPERT_STORE_UNSAFE,
                "one-part bundle must never authorize host release");

        ggml_moe_expert_store_ticket device_release = {};
        expect_status(ggml_moe_expert_store_begin_device_release(
                store, bundle, &device_release),
                GGML_MOE_EXPERT_STORE_OK, "begin one-part shadow cleanup");
        complete(store, device_release, "complete one-part shadow cleanup");
        destroy_store(store);
    }
}

static void test_destroy_preflight() {
    {
        ggml_moe_expert_store * store = make_store(1, 60, true);
        const ggml_moe_expert_key bundle = key(60, 0);
        register_bundle(store, bundle, 20, 20, 20);
        struct ggml_moe_expert_store_pin pin = {};
        expect_status(ggml_moe_expert_store_pin(
                store, bundle, GGML_MOE_EXPERT_TIER_HOST, &pin),
                GGML_MOE_EXPERT_STORE_OK, "pin before checked destroy");
        expect_status(ggml_moe_expert_store_destroy(store),
                GGML_MOE_EXPERT_STORE_BUSY,
                "exclusive store destroy must reject a pinned bundle");
        expect_status(ggml_moe_expert_store_unpin(store, &pin),
                GGML_MOE_EXPERT_STORE_OK, "unpin after rejected destroy");
        destroy_store(store);
    }

    {
        ggml_moe_expert_store * store = make_store(1, 60, true);
        const ggml_moe_expert_key bundle = key(61, 0);
        register_bundle(store, bundle, 20, 20, 20);
        ggml_moe_expert_store_ticket ticket = upload(store, bundle, 0);
        expect_status(ggml_moe_expert_store_destroy(store),
                GGML_MOE_EXPERT_STORE_BUSY,
                "exclusive store destroy must reject an active transition");
        expect_status(ggml_moe_expert_store_fail(store, &ticket),
                GGML_MOE_EXPERT_STORE_OK, "rollback transition after rejected destroy");
        destroy_store(store);
    }

    {
        ggml_moe_expert_store * store = make_store(1, 60, true);
        const ggml_moe_expert_key bundle = key(62, 0);
        register_bundle(store, bundle, 20, 20, 20);
        ggml_moe_expert_store_ticket ticket = upload(store, bundle, 0);
        complete(store, ticket, "upload before device-authoritative destroy");
        expect_status(ggml_moe_expert_store_begin_host_release(store, bundle, &ticket),
                GGML_MOE_EXPERT_STORE_OK, "release host before destroy preflight");
        complete(store, ticket, "enter device-only authority before destroy");
        struct ggml_moe_expert_store_pin pin = {};
        expect_status(ggml_moe_expert_store_pin(
                store, bundle, GGML_MOE_EXPERT_TIER_DEVICE, &pin),
                GGML_MOE_EXPERT_STORE_OK, "pin device-only authority before destroy");
        expect_status(ggml_moe_expert_store_destroy(store),
                GGML_MOE_EXPERT_STORE_BUSY,
                "exclusive store destroy must reject a device pin");
        expect_status(ggml_moe_expert_store_unpin(store, &pin),
                GGML_MOE_EXPERT_STORE_OK, "unpin device-only authority");
        expect_status(ggml_moe_expert_store_destroy(store),
                GGML_MOE_EXPERT_STORE_UNSAFE,
                "exclusive store destroy must reject device-only authority");
        expect_status(ggml_moe_expert_store_begin_download(store, bundle, &ticket),
                GGML_MOE_EXPERT_STORE_OK, "restore host after rejected destroy");
        complete(store, ticket, "complete host restoration before destroy");
        destroy_store(store);
    }
}

static void test_model_owned_atomic_inventory() {
    int model_owner = 0;
    uint8_t gate_data[64] = {};
    uint8_t up_data[64] = {};
    uint8_t down_data[96] = {};
    uint8_t shared_data[64] = {};
    int gate_tensor = 0;
    int up_tensor = 0;
    int down_tensor = 0;

    ggml_moe_expert_inventory_part parts[3] = {};
    expect_status(ggml_moe_expert_inventory_make_part(
            GGML_MOE_EXPERT_INVENTORY_FIELD_FFN_GATE_EXPS,
            &gate_tensor, gate_data, "blk.3.ffn_gate_exps.weight",
            64, 16, 8, 4, 4, 7, &parts[0]),
            GGML_MOE_EXPERT_STORE_OK, "classify gate tensor field");
    expect_status(ggml_moe_expert_inventory_make_part(
            GGML_MOE_EXPERT_INVENTORY_FIELD_FFN_UP_EXPS,
            &up_tensor, up_data, "blk.3.ffn_up_exps.weight",
            64, 16, 8, 4, 4, 7, &parts[1]),
            GGML_MOE_EXPERT_STORE_OK, "classify up tensor field");
    expect_status(ggml_moe_expert_inventory_make_part(
            GGML_MOE_EXPERT_INVENTORY_FIELD_FFN_DOWN_EXPS,
            &down_tensor, down_data, "blk.3.ffn_down_exps.weight",
            96, 24, 4, 8, 4, 8, &parts[2]),
            GGML_MOE_EXPERT_STORE_OK, "classify heterogeneous down tensor field");
    ggml_moe_expert_inventory_part swapped = {};
    expect_status(ggml_moe_expert_inventory_make_part(
            GGML_MOE_EXPERT_INVENTORY_FIELD_FFN_GATE_EXPS,
            &up_tensor, up_data, "blk.3.ffn_up_exps.weight",
            64, 16, 8, 4, 4, 7, &swapped),
            GGML_MOE_EXPERT_STORE_UNSAFE,
            "field/name classifier must detect swapped gate/up wiring");
    const ggml_moe_expert_inventory_group group = {
        &model_owner, GGML_MOE_EXPERT_INVENTORY_ARCH_OLMOE, 3, parts, 3,
    };
    expect_status(ggml_moe_expert_inventory_register(&group),
            GGML_MOE_EXPERT_STORE_OK, "register complete OLMoE atomic inventory group");

    struct ggml_moe_expert_inventory_snapshot state = {};
    expect_status(ggml_moe_expert_inventory_snapshot(&model_owner, &state),
            GGML_MOE_EXPERT_STORE_OK, "snapshot model-owned inventory");
    expect(state.model_serial != 0 && state.groups == 1 &&
           state.expert_bundles == 4 && state.parts == 3,
            "inventory snapshot must expose stable groups and expert bundles");
    expect(state.tensor_bytes == 224 && state.bundle_bytes == 224 &&
           state.rejected_groups == 0,
            "inventory snapshot must account heterogeneous atomic part bytes once");

    struct ggml_moe_expert_inventory_lookup gate = {};
    struct ggml_moe_expert_inventory_lookup down = {};
    expect_status(ggml_moe_expert_inventory_lookup(gate_data, 2, &gate),
            GGML_MOE_EXPERT_STORE_OK, "lookup gate part by stable tensor data");
    expect_status(ggml_moe_expert_inventory_lookup(down_data, 2, &down),
            GGML_MOE_EXPERT_STORE_OK, "lookup down part by stable tensor data");
    expect(gate.key.owner == state.model_serial &&
           gate.key.owner == down.key.owner && gate.key.expert == down.key.expert,
            "all three parts must resolve to one stable layer/expert identity");
    expect(gate.layer == 3 && gate.expert == 2 &&
           gate.role == GGML_MOE_EXPERT_PART_GATE &&
           down.role == GGML_MOE_EXPERT_PART_DOWN,
            "inventory lookup must preserve loader-supplied layer and role metadata");
    expect(gate.bundle_bytes == 56 && gate.expert_size == 16 &&
           down.expert_size == 24 && gate.type == 7 && down.type == 8 &&
           gate.part_types[0] == 7 && gate.part_types[1] == 7 &&
           gate.part_types[2] == 8 &&
           gate.part_data[0] == gate_data && gate.part_data[1] == up_data &&
           gate.part_data[2] == down_data,
            "inventory lookup must expose exact heterogeneous role accounting");
    expect_status(ggml_moe_expert_inventory_lookup(shared_data, 0, &gate),
            GGML_MOE_EXPERT_STORE_NOT_FOUND,
            "shared experts and unrelated tensors must remain unmanaged");

    ggml_moe_expert_inventory_group incomplete = group;
    incomplete.layer = 4;
    incomplete.part_count = 2;
    expect_status(ggml_moe_expert_inventory_register(&incomplete),
            GGML_MOE_EXPERT_STORE_UNSAFE,
            "incomplete gate/up group must be rejected atomically");

    ggml_moe_expert_inventory_part mismatched_parts[3] = {
        parts[0], parts[1], parts[2],
    };
    mismatched_parts[2].n_expert = 3;
    mismatched_parts[2].tensor_bytes = 72;
    ggml_moe_expert_inventory_group mismatched = group;
    mismatched.layer = 5;
    mismatched.parts = mismatched_parts;
    expect_status(ggml_moe_expert_inventory_register(&mismatched),
            GGML_MOE_EXPERT_STORE_UNSAFE,
            "mismatched gate/up/down expert counts must be rejected atomically");
    expect_status(ggml_moe_expert_inventory_snapshot(&model_owner, &state),
            GGML_MOE_EXPERT_STORE_OK, "snapshot after rejected groups");
    expect(state.groups == 1 && state.expert_bundles == 4 &&
           state.rejected_groups == 2,
            "rejected groups must not leave partial bindings");

    const uint64_t old_serial = state.model_serial;
    cleanup_serial = 0;
    cleanup_ranges = 0;
    ggml_moe_expert_inventory_set_unregister_callback(
            inventory_cleanup_probe, nullptr);
    expect_status(ggml_moe_expert_inventory_unregister_model(&model_owner),
            GGML_MOE_EXPERT_STORE_OK, "unregister model-owned inventory");
    expect(cleanup_serial == old_serial && cleanup_ranges == 3,
            "model unregister must synchronously publish serial and part ranges");
    expect_status(ggml_moe_expert_inventory_lookup(gate_data, 2, &gate),
            GGML_MOE_EXPERT_STORE_NOT_FOUND,
            "model unregister must remove every tensor binding");
    expect_status(ggml_moe_expert_inventory_register(&group),
            GGML_MOE_EXPERT_STORE_OK, "re-register model inventory incarnation");
    expect_status(ggml_moe_expert_inventory_snapshot(&model_owner, &state),
            GGML_MOE_EXPERT_STORE_OK, "snapshot re-registered model inventory");
    expect(state.model_serial != old_serial,
            "model pointer reuse must receive a fresh stable serial");
    expect_status(ggml_moe_expert_inventory_unregister_model(&model_owner),
            GGML_MOE_EXPERT_STORE_OK, "final model inventory unregister");

    int deepseek_owner = 0;
    ggml_moe_expert_inventory_group deepseek = group;
    deepseek.model = &deepseek_owner;
    deepseek.arch = GGML_MOE_EXPERT_INVENTORY_ARCH_DEEPSEEK4;
    expect_status(ggml_moe_expert_inventory_register(&deepseek),
            GGML_MOE_EXPERT_STORE_OK, "register complete DeepSeek V4 inventory group");
    expect_status(ggml_moe_expert_inventory_unregister_model(&deepseek_owner),
            GGML_MOE_EXPERT_STORE_OK, "unregister DeepSeek V4 inventory");
    ggml_moe_expert_inventory_set_unregister_callback(nullptr, nullptr);
}

static void test_fixed_slots_and_lru() {
    ggml_moe_expert_store * store = make_store(2, 60);
    const ggml_moe_expert_key first = key(44, 0);
    const ggml_moe_expert_key second = key(44, 1);
    const ggml_moe_expert_key third = key(44, 2);
    register_bundle(store, first, 20, 20, 20);
    register_bundle(store, second, 20, 20, 20);
    register_bundle(store, third, 20, 20, 20);

    ggml_moe_expert_store_ticket ticket = upload(store, first, 0);
    complete(store, ticket, "fill first fixed slot");
    ticket = upload(store, second, 1);
    complete(store, ticket, "fill second fixed slot");

    struct ggml_moe_expert_store_pin touch = {};
    expect_status(ggml_moe_expert_store_pin(
            store, first, GGML_MOE_EXPERT_TIER_DEVICE, &touch),
            GGML_MOE_EXPERT_STORE_OK, "touch first bundle through pin");
    expect_status(ggml_moe_expert_store_unpin(store, &touch),
            GGML_MOE_EXPERT_STORE_OK, "release LRU touch pin");

    ggml_moe_expert_store_selection selected = {};
    expect_status(ggml_moe_expert_store_select_slot(store, 60, &selected),
            GGML_MOE_EXPERT_STORE_OK, "select LRU victim from full fixed slots");
    expect(selected.occupied && same_key(selected.victim, second) && selected.slot == 1,
            "untouched second bundle should be the LRU victim");
    expect_status(ggml_moe_expert_store_begin_upload(store, third, selected.slot, &ticket),
            GGML_MOE_EXPERT_STORE_SLOT_OCCUPIED,
            "selection must not implicitly overwrite an atomic bundle");

    ggml_moe_expert_store_ticket release = {};
    expect_status(ggml_moe_expert_store_begin_device_release(
            store, selected.victim, &release),
            GGML_MOE_EXPERT_STORE_OK, "prepare selected shadow victim release");
    complete(store, release, "release selected shadow victim");
    ticket = upload(store, third, selected.slot);
    complete(store, ticket, "fill released fixed slot with third bundle");

    const struct ggml_moe_expert_store_snapshot state = snapshot(store);
    expect(state.bundle_count == 3 && state.occupied_slots == 2 &&
           state.slot_payload_bytes == 120 && state.slot_capacity_bytes == 120,
            "fixed slots must account whole bundles without partial projections");
    expect(state.logical_bytes == 180 && state.host_valid_bytes == 180 &&
           state.device_valid_bytes == 120 && state.duplicate_bytes == 120,
            "shadow LRU replacement must preserve all authoritative host bundles");
    expect(state.device_releases_started == 1 &&
           state.device_releases_completed == 1,
            "actual LRU replacement must increment device-release counters");

    destroy_store(store);
}

int main() {
    test_registration_and_accounting();
    test_shadow_safety_failure_and_generation();
    test_exclusive_metadata_transitions();
    test_transition_aba_and_atomic_release_gate();
    test_destroy_preflight();
    test_model_owned_atomic_inventory();
    test_fixed_slots_and_lru();

    if (failures != 0) {
        std::fprintf(stderr, "%d expert-store tests failed\n", failures);
        return 1;
    }
    std::printf("MoE expert-store tests passed\n");
    return 0;
}
